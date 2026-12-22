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
import inspect
import json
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


# The arguments that name chat rows. The mind may give a row by the short id its memory view prints; everything past
# this point compares, hashes and stores full addresses only, so this is the one place that turns the one into the other.
ROW_ARGUMENTS = {
    "memory_read": ("from", "to"),
    "chronicle_write": ("covers", "over", "quotes"),
    "memory_mark": ("address",),
    "tell_task": ("quote",),
    "start_task": ("owner_source", "owner_quote"),
    "set_task_retention": ("owner_source",),
    "set_task_cost_cap": ("owner_source",),
}
_ROW_KEYS = frozenset({"from", "to", "address"})  # where an object names rows; its other values (a quote's words) stay


def full_row_arguments(ctx: Any, name: str, args: dict[str, Any]) -> ToolResult | None:
    """Each short row id in this call's row arguments as that row's full address (``chat_chain.full_address``), or a
    typed refusal of the whole call where one names no such row."""
    named = [key for key in ROW_ARGUMENTS.get(name, ()) if args.get(key)]
    if not named:
        return None
    from ouroboros.chat_chain import RowAddressError, full_address
    from ouroboros.store import StoreError
    from ouroboros.tool_access import canonical_data_root

    root = canonical_data_root(ctx)

    def full(value: Any) -> Any:
        if isinstance(value, str):
            return full_address(root, value)
        if isinstance(value, list):
            return [full(item) for item in value]
        return ({key: full(item) if key in _ROW_KEYS else item for key, item in value.items()}
                if isinstance(value, dict) else value)

    form = "the full address, row:<chat_id>@<ts>#<first 12 hex of row_sha256>" + (
        ", as memory_read(rows=true) prints it (period narrows that read)" if repair_call_available(ctx, "memory_read") else "")
    try:
        args.update({key: full(args[key]) for key in named})
    except RowAddressError as exc:
        status = str(exc.resolution["status"])
        why = ("no row stands at that number" if status == "row_missing" else "the row at that number has another "
               "digest, so a character was miscopied or the row's words were revised since")
        return ToolResult(status="error", code="TOOL_ARG_ERROR", meta={"reason_code": status}, text=(
            f"⚠️ TOOL_ARG_ERROR ({name}): {exc.resolution['given']!r} names no chat row ({status}): {why}. Nothing was "
            f"done. Copy the id whole from the view that shows the row, or give {form}."))
    except (OSError, StoreError) as exc:
        return ToolResult(status="unavailable", code="CAPABILITY_UNAVAILABLE", meta={"reason_code": "row_unreadable"}, text=(
            f"⚠️ CAPABILITY_UNAVAILABLE ({name}): a row this call names by its short id could not be read now "
            f"({type(exc).__name__}: {exc}). Nothing was done. Repeat the call later, or give {form}."))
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
