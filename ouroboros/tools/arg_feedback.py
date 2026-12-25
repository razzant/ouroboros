"""What a tool says of an argument it did not obey, and which calls it may name (DEVELOPMENT "LLM-first affordances").

Models may fill optional keys (OpenAI's Responses API tries strict mode when a
function tool leaves `strict` unset, so the OpenRouter lane sends `strict: false`). A value
that asks for nothing takes the omitted path and the result says so in one line; a
value that asks for something the call cannot serve is refused ONCE, typed, naming
the field, the value received and the repair — a refusal that only restates the
rule is retried unchanged. A reply names a repair call only where this caller may make it
(``repair_call_available``), read_file's refusal of a file that is not UTF-8 text included (``not_text_refusal``).
A chat row named by its short id becomes its full address here, before the tool runs (``full_row_arguments``).
"""

from __future__ import annotations

import collections
import functools
import inspect
import json
import re
import unicodedata
from typing import Any, Collection, Iterable

from ouroboros.tools.tool_result import (
    ToolResult, _publish_tool_result, _published_tool_result, _replace_tool_result,
)


def ignored_argument_note(name: str, value: Any, why: str) -> str:
    """One result line for an argument that took the omitted path.

    A blank text says no more than its length, so it is echoed by its length where that is shorter
    (``<9000 whitespace characters>``); a short one keeps its exact spelling (``' '``).
    """
    shown = repr(value)
    if isinstance(value, str) and not value.strip():
        shown = min(shown, f"<{len(value)} whitespace characters>", key=len)
    return f"{name}={shown} ignored: {why}"


def with_argument_notes(ctx: Any, result: str, notes: list[str]) -> str:
    """Keep an inner producer's typed outcome when disclosing omitted arguments."""
    if not notes:
        return result
    text = result + "\n" + "\n".join(notes)
    prior = _published_tool_result(ctx, None)
    if isinstance(prior, ToolResult) and prior.text == result:
        return _publish_tool_result(ctx, _replace_tool_result(prior, text=text))
    return text


def payload_item_feedback(
    ctx: Any, items: Any, properties: dict, *, item_label: str, options: dict,
) -> tuple[str, list[str]]:
    """Validate file/edit payloads before writes; harmless extras take omission.

    The item schema owns the consumed keys. Other keys cannot override the call:
    empty values and repeats of call-wide options are disclosed, requested changes
    are refused together so no sibling is written under an unintended contract.
    """
    problems, notes = [], []
    if not isinstance(items, list):
        problems.append(f"{item_label} payload={items!r}: use an array of objects")
    else:
        for idx, item in enumerate(items, 1):
            name = f"{item_label} {idx}"
            if not isinstance(item, dict):
                problems.append(f"{name}={item!r}: not an object; use an object with {', '.join(properties)}")
                continue
            for key, value in item.items():
                if key in properties:
                    continue
                repeated = key in options and type(value) is type(options[key]) and value == options[key]
                empty = value is None or value == "" or value == [] or value == {}
                if repeated or empty:
                    notes.append(ignored_argument_note(
                        f"{name}.{key}", value,
                        "same as the call-wide option" if repeated else "empty optional value",
                    ))
                else:
                    repair = (f"set {key}={value!r} on a separate call" if key in options
                              else f"remove {key}; item fields are {', '.join(properties)}")
                    problems.append(f"{name}.{key}={value!r}: cannot override this call; {repair}")
    refusal = argument_refusal(ctx, "TOOL_ARG_ERROR", problems, effect="Nothing was written.") if problems else ""
    return refusal, notes


def argument_refusal(
    ctx: Any, identifier: str, problems: Iterable[str], *, effect: str = "",
) -> str:
    """Publish one typed refusal naming every violated constraint (the W2 shape).

    ``identifier`` stays the first-line marker so each domain keeps its own code
    in the text; the typed ``TOOL_ARG_ERROR`` is what status and outcome readers
    read. ``effect`` states what the refused call did NOT do.
    """
    text = f"⚠️ {identifier}: " + "; ".join(str(item).rstrip(". ") for item in problems) + "."
    if effect:
        text += f" {effect}"
    return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=text))


def repair_call_available(ctx: Any, tool: str) -> bool:
    """Whether a tool's reply (a refusal's repair, a notice's workaround, a reader pointer) may name ``tool`` as the
    call that works for this caller: not withheld by the task contract's ``disabled_tools`` (dispatch refuses it even
    where a consciousness schema still shows it), in a subagent profile's set, and granted by a Presence ceiling with
    no host-bound arguments (a bound call is not the call the text would name). For a caller outside those profiles it
    answers True for any tool that is not withheld; one outside the core tools (``tool_capabilities.CORE_TOOL_NAMES``)
    is loaded on demand, so a reply naming it says that ``enable_tools`` gives its call schema where that call is the
    caller's too (``not_text_refusal``)."""
    from ouroboros.contracts.task_contract import canonical_tool_name
    from ouroboros.presence_authority import presence_ceiling_from_context
    from ouroboros.tool_access_roots import active_tool_profile
    from ouroboros.tool_capabilities import ACTING_SUBAGENT_TOOL_NAMES, LOCAL_READONLY_SUBAGENT_TOOL_NAMES
    from ouroboros.tools.registry_guards import _disabled_tools

    try:
        profile = {"local_readonly_subagent": LOCAL_READONLY_SUBAGENT_TOOL_NAMES,
                   "acting_subagent": ACTING_SUBAGENT_TOOL_NAMES}.get(active_tool_profile(ctx))
        ceiling = presence_ceiling_from_context(ctx)
        grants = [] if ceiling is None else [grant for grant in ceiling.tool_grants if canonical_tool_name(grant.name) == tool]
        return (tool not in _disabled_tools(ctx) and (profile is None or tool in profile)
                and (ceiling is None or len(grants) == 1 and not grants[0].bindings))
    except ValueError:  # an unreadable carrier proves nothing
        return False


# What a call gives to a file, a search or a command is compared or run letter by letter, and what goes to another's tool
# is that tool's to read; the call a gateway makes of a tool of mine has its own turn here.
_LITERAL_CALLS = frozenset({"browse_page", "browser_action", "call_mcp_tool", "call_tool", "query_data", "skill_exec", "web_search"})
_LITERAL = frozenset({"read", "list", "search", "write", "edit", "vcs", "shell", "service"})  # of a call with such a target
_WORDS_TO_OTHERS = frozenset({"delegate_start", "review_change"})  # save these: what I tell a delegate or reviewers of it
_AS_WRITTEN = frozenset({"anchor", "old_str", "query", "search", "words"})  # what a call looks for, wherever it looks


def full_row_arguments(ctx: Any, name: str, args: dict[str, Any]) -> ToolResult | None:
    """Each short row id in this call's arguments (``chat_chain.short_address``) written out as the row's full address
    before anything is compared, stored or sent: the mind names a row as its view prints it, and no list says which
    arguments may. A value that is an id names a row, or the whole call is refused, typed; one inside a longer text is
    written out where it names one. Quoted words, and what is taken letter by letter, stay as they came."""
    from ouroboros.chat_chain import RowAddressError, full_address, full_addresses, short_ids
    from ouroboros.store import StoreError
    from ouroboros.tool_access import canonical_data_root
    from ouroboros.tools.tool_resolution import _target_binding_operation

    if name in _LITERAL_CALLS or name not in _WORDS_TO_OTHERS and _target_binding_operation(name, args) in _LITERAL:
        return None

    def full(value: Any, key: str = "") -> Any:
        """``value`` as it stands under ``key``: a mark's ``quote`` is words, a relay's list of them names rows, and
        ``owner_words`` are words unless they are an id."""
        if key in _AS_WRITTEN or key == "quote" and isinstance(value, str):
            return value
        if isinstance(value, str) and (held := short_ids(value)) and (held == "all" or key != "owner_words"):
            return (full_address if held == "all" else full_addresses)(canonical_data_root(ctx), value)
        if isinstance(value, list):
            return [full(item, key if key == "quotes" else "") for item in value]
        return ({name: item if key == "quotes" and name == "text" else full(item, name) for name, item in value.items()}
                if isinstance(value, dict) else value)

    def form() -> str:
        return "the full address, row:<chat_id>@<ts>#<first 12 hex of row_sha256>" + (
            ", as memory_read(rows=true) prints it (period narrows that read)" if repair_call_available(ctx, "memory_read") else "")

    try:
        args.update(full(args))
    except RowAddressError as exc:
        status = str(exc.resolution["status"])
        why = ("no row stands at that number" if status == "row_missing" else "the row at that number has another "
               "digest, so a character was miscopied or the row's words were revised since")
        return ToolResult(status="error", code="TOOL_ARG_ERROR", meta={"reason_code": status}, text=(
            f"⚠️ TOOL_ARG_ERROR ({name}): {exc.resolution['given']!r} names no chat row ({status}): {why}. Nothing was "
            f"done. Copy the id whole from the view that shows the row, or give {form()}."))
    except (OSError, StoreError) as exc:
        return ToolResult(status="unavailable", code="CAPABILITY_UNAVAILABLE", meta={"reason_code": "row_unreadable"}, text=(
            f"⚠️ CAPABILITY_UNAVAILABLE ({name}): a row this call names by its short id could not be read now "
            f"({type(exc).__name__}: {exc}). Nothing was done. Repeat the call later, or give {form()}."))
    return None


def not_text_refusal(ctx: Any, shown: str, root: str, path: str, target: Any, exc: UnicodeDecodeError,
                     selectors: str = "") -> str:
    """read_file's published refusal of a file that is not UTF-8 text (``shown``, as read_file names it): what its first
    bytes say it is (``archive_reader.byte_kind``) and, only where this caller may call it, the reader that opens that
    kind; the ZIP call keeps the read's ``root``, ``path`` and a skill payload's ``selectors``. A reader outside the
    core tools also says that ``enable_tools`` gives its call schema (true of a staged load and of the text gateway,
    whose tools stay fixed), only where that is the caller's too. A container whose header does not tell its tracks is
    sent to the frame cutter as a try."""
    from ouroboros import work_domain
    from ouroboros.archive_reader import byte_kind
    from ouroboros.tool_capabilities import CORE_TOOL_NAMES

    try:  # a work file through the confined intake, as its text read was (``work_domain.read_bytes``)
        kind, media = byte_kind(work_domain.read_bytes(target, limit=64))
    except OSError:
        kind = media = ""
    where = json.dumps(str(target))
    readers = {"a ZIP archive": ("read_archive", f"read_archive(root={json.dumps(root)}, path={json.dumps(path)}"
                                                 f"{selectors}) lists it and reads one member's text"),
               "a PDF": ("extract_pdf_text", f"extract_pdf_text(path={where}) reads its text layer"),
               "image": ("view_image", f"view_image(path={where}) shows it"),
               "video": ("extract_video_frames", f"extract_video_frames(path={where}) can try to cut still frames "
                                                   "from it if it carries pictures")}
    tool, call = readers.get(kind) or readers.get(media) or ("", "")
    if tool and tool not in CORE_TOOL_NAMES and repair_call_available(ctx, "enable_tools"):
        call += f' (enable_tools(tools="{tool}") gives its call schema)'  # an on-demand reader
    named = f"; {call}" if tool and repair_call_available(ctx, tool) else ""
    return _publish_tool_result(ctx, ToolResult(status="error", code="LEGACY_TOOL_ERROR", text=(
        f"⚠️ READ_FILE_ERROR: {shown} is not UTF-8 text"
        + (f" (it is {kind}){named}." if kind else f" ({type(exc).__name__}: {exc})."))))


ABSENT: Any = object()  # a handler default that tells an omitted key from an explicit null


def read_end_spelling(ctx: Any, call: dict, max_lines: Any, end_line: Any, end_char: Any) -> tuple[Any, list, str]:
    """``(max_lines, notes, refusal)`` for read_file's ``end_line``/``end_char``, outside its schema.

    ``end_line`` is the inclusive last line, counted from the start the renderer uses (``start_line``
    floored at 1). ``end_char`` could count from the window or from the file, so it is refused with the
    call that reads the window's characters. A null takes the omitted path; ``call`` keeps the read's
    other arguments, and each named call keeps them and the call's other limit, reading the same file from
    the same cursor no further than asked. The default ``max_lines`` (2000) asks for nothing within it.
    """
    try:
        start = max(1, int(call.get("start_line", 1)))
    except (TypeError, ValueError):
        start = 1

    def ready(limit: str) -> str:
        kept = "".join(f", {key}={json.dumps(call[key])}" for key in (
            "root", "bucket", "skill_name", "start_char", limit) if call.get(key) not in (None, "", 0))
        return f"read_file(path={json.dumps(call['path'])}{kept}, start_line={start}, "

    text = str(end_line).strip() if isinstance(end_line, (int, str)) and not isinstance(end_line, bool) else ""
    try:  # str.isdigit() also admits digits int() refuses ("²")
        end = int(text) if text[text.startswith("-"):].isdigit() else None
    except ValueError:
        end = None
    want = None if end is None else end - start + 1
    notes = [ignored_argument_note(name, None, "empty optional value")
             for name, value in (("end_line", end_line), ("end_char", end_char)) if value is None]
    if end_char not in (None, ABSENT):  # the named call keeps the line window this call would have read
        try:
            lines = want if want and want >= 1 else None if max_lines is None else max(1, int(max_lines))
        except (TypeError, ValueError):
            lines = None
        call = {**call, "max_lines": lines}
        return max_lines, notes, argument_refusal(ctx, "TOOL_ARG_ERROR", [
            f"end_char={end_char!r} could count from the window or from the file; max_chars counts the window's "
            f"characters after start_char: {ready('max_lines')}max_chars=<characters>), "
            "with start_line=1 for the file's"],
            effect="Nothing was read.")
    if end_line in (None, ABSENT):
        return max_lines, notes, ""
    if want is None or want < 1 or max_lines not in (None, want) and not (max_lines == 2000 and want <= 2000):
        conflict = ("is not a whole line number" if want is None else f"is before start_line={start}" if want < 1
                    else f"asks for {want} lines from start_line={start}, max_lines={max_lines!r} for another number")
        return max_lines, notes, argument_refusal(ctx, "TOOL_ARG_ERROR", [
            f"end_line={end_line!r} {conflict}; {ready('max_chars')}max_lines=<lines>)"], effect="Nothing was read.")
    return want, notes + [f"end_line={end} read as max_lines={want} from start_line={start}"], ""


# --- a slipped argument NAME ------------------------------------------------

# A refused key is repeated only where that helps and stays safe; values never are.
ARG_NAME_ECHO_MAX = 40


def _one_character_apart(longer: str, shorter: str) -> bool:
    """Whether ``longer`` is ``shorter`` with exactly one character added."""
    for index in range(len(longer)):
        if longer[:index] + longer[index + 1:] == shorter:
            return True
    return False


def _folded_arg_name(name: str) -> str:
    """An ASCII parameter name with its case and word separator set aside."""
    return name.lower().replace("-", "_").replace(" ", "_")


def arg_name_relation(rejected: str, candidate: str) -> bool:
    """Whether one parameter NAME is a plausible single slip of the other.

    A slip is ONE edit of the same name (a single extra character, a single
    dropped character, or two neighbouring characters swapped), or the same
    ASCII name in another case or with ``-``/space for ``_``. Nothing else
    counts. A prefix, a subsequence, a substitution or a different word
    (``date``/``data``) names a DIFFERENT parameter, and offering one for
    the other would be a false repair. Real words one edit apart still match
    here; ``arg_name_hints`` decides which may be offered.
    """
    if abs(len(rejected) - len(candidate)) > 1 or not rejected or not candidate or rejected == candidate:
        return False
    if len(rejected) == len(candidate) + 1:
        return _one_character_apart(rejected, candidate)
    if len(candidate) == len(rejected) + 1:
        return _one_character_apart(candidate, rejected)
    if len(rejected) == len(candidate):
        if rejected.isascii() and _folded_arg_name(rejected) == _folded_arg_name(candidate):
            return True
        diffs = [i for i, (a, b) in enumerate(zip(rejected, candidate)) if a != b]
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1:
            i = diffs[0]
            if rejected[i] == candidate[i + 1] and rejected[i + 1] == candidate[i]:
                return True
    return False


def arg_name_hints(
    rejected: Iterable[str], public: Collection[str], *,
    supplied: Collection[str] = (), vocabulary: Collection[str] = (),
) -> list[tuple[str, str]]:
    """``(refused key as shown, parameter)`` for each key with ONE intended destination.

    EVERY refused key first claims every ``public`` name it could be a slip of,
    whether or not it may be shown or guessed, so an ambiguous key still blocks
    the others. A hint then needs one destination that no other key claims and
    that the call did not send (``supplied``: the extra key is something else).
    A key some built-in declares (``vocabulary``), as spelled or as an ASCII case/separator
    variant of a word other than its own destination, is a word the model meant, not
    a slip. Anything less yields nothing: the choice belongs to the model.
    """
    claims = {name: [param for param in public if arg_name_relation(name, param)] for name in sorted(rejected)}
    claimants = collections.Counter(param for found in claims.values() for param in found)
    hints: list[tuple[str, str]] = []
    for name, found in claims.items():
        if len(found) != 1 or claimants[found[0]] != 1 or found[0] in supplied or name in vocabulary:
            continue
        if name.isascii():
            folded = _folded_arg_name(name)
            if any(word != found[0] and word.isascii() and _folded_arg_name(word) == folded for word in vocabulary):
                continue  # another built-in's word is also plausible
        if shown := shown_arg_name(name, public):
            hints.append((shown, found[0]))
    return hints


def shown_arg_name(name: str, public: Collection[str]) -> str:
    """How a refusal may repeat a refused key; ``""`` when it must not.

    A short printable ASCII key is shown with literal backslashes doubled. A
    short key that is one ``public`` name plus ONE invisible format or
    space character is shown escaped, so its sender can see that character. A
    private ``_`` key, a control character, any other non-ASCII text (look-alike
    letters included) and an overlong key are never repeated.
    """
    if not 0 < len(name) <= ARG_NAME_ECHO_MAX or name.startswith("_"):
        return ""
    if name.isascii():
        return name.replace("\\", "\\\\") if name.isprintable() else ""
    odd = [index for index, char in enumerate(name) if not char.isascii()]
    if len(odd) != 1 or unicodedata.category(name[odd[0]]) not in ("Cf", "Zs"):
        return ""
    if name[:odd[0]] + name[odd[0] + 1:] not in public:
        return ""
    return name.encode("unicode_escape").decode("ascii")


def missing_public_params(handler: Any, parameters: Any, args: dict[str, Any]) -> tuple[str, ...]:
    """Shown REQUIRED fields absent from an already-refused call.

    A field counts only when the shown ``parameters`` require it AND the
    handler declares it by name with no default: a handler that supplies its
    own default is not missing anything. ``**kwargs`` beside it changes
    nothing, and a field only ``**kwargs`` would take is the handler's own to
    require. Naming never refuses: an unknown key or a failed bind already did.
    """
    try:
        properties = parameters.get("properties")
        required = parameters.get("required")
        if not isinstance(properties, dict) or not isinstance(required, list):
            return ()
        signature = inspect.signature(handler)
    except (AttributeError, TypeError, ValueError):
        return ()
    declared = signature.parameters
    positional = [p for p in declared.values() if p.kind in (
        inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    filled = positional[0].name if positional else ""   # the ctx slot, filled by the caller
    missing: list[str] = []
    for name in required:
        name = str(name)
        if name not in properties or name.startswith("_") or name in args:
            continue
        parameter = declared.get(name)
        if parameter is None or parameter.default is not inspect.Parameter.empty:
            continue
        if name == filled:
            continue     # the caller fills this slot itself, not the model
        if parameter.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                  inspect.Parameter.KEYWORD_ONLY):
            continue     # a name the call cannot pass by keyword
        missing.append(name)
    return tuple(missing)


_JSON_TYPES = ("null", "boolean", "string", "object", "array", "integer", "number")


def _json_type(validator: Any, value: Any) -> str:
    return next((kind for kind in _JSON_TYPES if validator.is_type(value, kind)), "another type")


def _type_faults(validator: Any, errors: Any) -> list[tuple[Any, list]]:
    """What the errors of one schema check say of types: ``(error, kinds)``, the types declared for a value of another.

    ``kinds`` is empty for a place nobody can read (``error.cause``) and for a literal of the value's own type that is
    not this value: the handler judges that, and a union learns which branch was not meant. A literal declares its own
    type unless a ``type`` stands beside it.
    """
    faults: list = []
    for error in errors:
        word, said = error.validator, error.validator_value
        if error.cause:
            faults.append((error, []))
        elif word == "type":
            faults.append((error, said if isinstance(said, list) else [said]))
        elif word in ("const", "enum"):
            kinds = [_json_type(validator, literal) for literal in (said if word == "enum" else [said])]
            own = "type" in error.schema or any(validator.is_type(error.instance, kind) for kind in kinds)
            faults.append((error, [] if own else kinds))  # a string stays a string whatever it spells
        elif word in ("anyOf", "oneOf") and error.context:
            branches: dict[Any, list] = {}
            for nested in error.context:
                branches.setdefault(nested.schema_path[0], []).append(nested)
            judged = _union_branches(validator, error, branches.values())
            if all(judged):
                faults.extend(_union_faults(error, judged))
    return faults


def _rules_out_object_shape(error: Any) -> bool:
    if error.cause or not (error.validator == "required" or (
            error.validator == "additionalProperties" and error.validator_value is False)):
        return False
    # Skip the branch index and failing keyword. Walk only conjunctive paths;
    # items is unindexed for homogeneous arrays and indexed for older tuples.
    # additionalProperties adds no schema key; patternProperties adds the pattern.
    path = collections.deque(list(error.schema_path)[1:-1])
    while path:
        word = path.popleft()
        if word == "items":
            if path and isinstance(path[0], int):
                path.popleft()
        elif word in ("properties", "patternProperties", "allOf", "prefixItems"):
            index_type = str if word in ("properties", "patternProperties") else int
            if not path or not isinstance(path.popleft(), index_type):
                return False
        elif word != "additionalProperties":
            return False
    return True


def _union_branches(validator: Any, union: Any, branches: Iterable[list]) -> list[list]:
    """Incompatible object shapes can narrow a type comparison, but never refuse a call on their own."""
    judged = [(branch, _type_faults(validator, branch)) for branch in branches]
    if isinstance(union.instance, (dict, list)):
        compatible = [faults for branch, faults in judged if not any(map(_rules_out_object_shape, branch))]
        # Do not report a different outer type just because no shape fits.
        if any(not any((kinds or error.cause) and error.absolute_path == union.absolute_path
                       for error, kinds in faults) for faults in compatible):
            return compatible
    return [faults for _, faults in judged]


def _union_faults(union: Any, branches: list) -> list[tuple[Any, list]]:
    """The faults of a union that has one in every branch. Meant are the branches that take the value's own type and,
    where any does, hold its literals; they are told by their deepest. Where none takes that type, all are told as one."""
    here = len(union.absolute_path)
    refused = [[kind for error, kinds in branch if len(error.absolute_path) == here for kind in kinds]
               for branch in branches]
    others = [kind for kinds in refused for kind in kinds]
    fitting = [branch for branch, kinds in zip(branches, refused) if not kinds]
    meant = [branch for branch in fitting if _literals_fit(branch)]
    if not fitting:
        return [(union, others)]
    for branch in meant or fitting:
        if not any(kinds for _error, kinds in branch):  # its types fit, or nobody can say
            return branch
    leaves = [fault for branch in meant or fitting for fault in branch if fault[1]]
    deepest = max(len(error.absolute_path) for error, _kinds in leaves)
    return [fault for fault in leaves if len(fault[0].absolute_path) == deepest]


def _literals_fit(branch: list) -> bool:
    # A literal in the same schema cell as an unsatisfied explicit type repeats that type fault.
    def cell(error):
        return tuple(error.absolute_path), tuple(error.absolute_schema_path)[:-1]

    wrong_types = {cell(error) for error, kinds in branch if kinds and error.validator == "type"}
    return all(kinds or error.cause or (error.validator in ("enum", "const") and cell(error) in wrong_types)
               for error, kinds in branch)


@functools.cache
def _type_reader(base: Any) -> Any:
    """The jsonschema class ``base`` for reading types alone. A ``pattern`` says nothing of them and is left out, save
    in an ``if``; a word nobody can read (another dialect's pattern, a reference not held) is an error at its place,
    ``cause`` and all, so whatever does not need that word is still judged."""
    from jsonschema import ValidationError, validators
    from referencing.exceptions import Unresolvable

    def readable(stock):
        def word(validator, value, instance, schema):
            try:
                yield from stock(validator, value, instance, schema) or ()
            except (re.error, Unresolvable) as exc:
                yield ValidationError("", cause=exc)
        return word

    def if_(validator, condition, instance, schema):  # decided only where an outcome says something of types
        told = {word: [*validator.descend(instance, schema[word], schema_path=word)]
                for word in ("then", "else") if word in schema}
        if any(kinds or error.cause for errors in told.values() for error, kinds in _type_faults(validator, errors)):
            if isinstance(condition, dict):  # by every word: ``$schema`` takes this copy of the validator back to ``base``
                condition = {**condition, "$schema": base.META_SCHEMA["$schema"]}
            yield from told.get("then" if validator.evolve(schema=condition).is_valid(instance) else "else", ())

    own = {"if": if_, "pattern": lambda *_: ()}
    return validators.extend(base, {word: readable(own.get(word, stock)) for word, stock in base.VALIDATORS.items()})


def json_type_refusal(name: str, schema: Any, args: dict[str, Any]) -> ToolResult | None:
    """The ordinary argument refusal of a call that gives a value ``schema`` declares, at any depth, another JSON type,
    else None.

    Asked only for a call whose model route leaves the types to its caller
    (``claudexor_model_source.leaves_argument_types``). A null is a type like any other. Every other word of the schema
    stays with dispatch and the handlers, which run calls the schema alone would refuse: one ``path`` for all of
    ``edit_batch``'s edits, a ``list_files`` depth over its maximum, a literal no list holds. Where nobody can say which
    types a call needs (nothing is fetched), it is refused in those words.
    """
    from jsonschema import validators
    from referencing import Registry

    from ouroboros.utils import truncate_within_limit

    declared: dict[str, list] = {}
    given: dict[str, str] = {}
    unread: dict[str, str] = {}
    try:
        base = validators.validator_for(schema)
        base.check_schema(schema, format_checker=None)  # a pattern Python cannot read leaves the other words standing
        validator = _type_reader(base)(schema, registry=Registry())
        for error, kinds in _type_faults(validator, validator.iter_errors(args)):
            path = "/".join(map(str, error.absolute_path)) or "arguments"
            if kinds:
                declared[path] = list(dict.fromkeys([*declared.get(path, []), *kinds]))
                given[path] = _json_type(validator, error.instance)
            elif error.cause:
                unread[path] = ("a pattern Python cannot read" if isinstance(error.cause, re.error)
                                else "a reference it does not hold, and nothing is fetched")
    except Exception:  # a schema that breaks its own rules and one that never ends share no base
        return ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
            f"⚠️ TOOL_ARG_ERROR ({name}): this tool's own schema is invalid, so the call's arguments cannot be checked. "
            "Nothing ran, and other arguments do not change that."))
    if not declared and not unread:
        return None
    said = [f"{truncate_within_limit(path, 160)} must be {' or '.join(kinds)}, got {given[path]}"
            for path, kinds in declared.items()] or [
        f"the JSON type of {truncate_within_limit(path, 160)} cannot be established: this tool's schema leaves it to {what}"
        for path, what in unread.items()]
    more = f"; {len(said) - 3} more" if len(said) > 3 else ""
    repair = "send the call again with the declared JSON types." if declared else (
        "the same call will be refused again, one that does not need that part of the schema can run.")
    null = " Leave an optional argument out instead of sending null." if "null" in given.values() else ""
    return ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
        f"⚠️ TOOL_ARG_ERROR ({name}): {'; '.join(said[:3])}{more}. Nothing ran; {repair}{null}"))


def argument_type_refusal(registry: Any, name: str, args: dict[str, Any], outside: Any = None) -> ToolResult | None:
    """``json_type_refusal`` by the schema this registry shows for ``name``; ``outside`` is the descriptor an extension's
    tool is dispatched by. The two doors answer for their envelope, a completion control for its own arguments."""
    from ouroboros.tool_capabilities import GATEWAY_TOOL_NAMES, completion_control_call
    from ouroboros.tools.tool_resolution import _normalize_tool_call_args, _shown_parameters

    if name in GATEWAY_TOOL_NAMES or completion_control_call(name):
        return None
    if (entry := registry._entries.get(name)) is None:
        return json_type_refusal(name, (outside or {}).get("schema") or {}, args)
    args = dict(args)
    _normalize_tool_call_args(entry, args)  # under the names the handler gets
    return json_type_refusal(name, _shown_parameters(entry, registry), args)
