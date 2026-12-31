"""Owner Context library over the usage ledger and verified, redacted request evidence.

This is a display projection, not a byte export or a provider input receipt. The
selected attempt's replies are never opened; a replayed turn or tool result is
input only when it is actually part of this attempt's saved candidate.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
import zlib
from datetime import datetime
from pathlib import Path

from ouroboros import context_attempt_reader, redaction, usage_store
from ouroboros.anthropic_native_custody import custody_private_key
from ouroboros.llm_messages import route_only_block
from ouroboros.route_inspection import _response_outcome
from ouroboros.tool_capabilities import DuplicateToolArgument, load_unique_tool_json, unique_tool_fields

_PAGE_SIZE = 40
_SCAN_SIZE = 512
_REQUEST_BYTES = 64 * 1024 * 1024
_FIRST_ROW = 2**63 - 1
_LIST_COLUMNS = """
    rowid AS position, seq_first, attempt_id, task_id, root_task_id, parent_task_id,
    kind, category, source, model, provider, state, prompt_tokens, cached_tokens,
    COALESCE(ts_reserved, ts_dispatched, ts_final, ts_last) AS at,
    json_type(extra, '$.physical_failure')='object' AS physical_failure,
    json_extract(extra, '$.physical_failure.stage') AS failure_stage,
    json_extract(extra, '$.physical_failure.provider_status_code') AS failure_status,
    json_extract(extra, '$.physical_failure.stream_rejected') AS failure_rejected,
    json_extract(extra, '$.physical_failure.exception_type') AS failure_exception,
    json_extract(extra, '$.model_response.outcome') AS model_outcome
"""
_PAGE_SQL = f"SELECT {_LIST_COLUMNS} FROM attempts WHERE rowid<? ORDER BY rowid DESC LIMIT ?"
_ITEM_SQL = f"SELECT {_LIST_COLUMNS} FROM attempts WHERE attempt_id=?"
_POSITION_SQL = f"SELECT {_LIST_COLUMNS} FROM attempts WHERE rowid=? AND seq_first=?"
_METADATA = ("model", "provider", "task_id", "root_task_id", "parent_task_id", "attempt_id", "category", "source",
             "at", "state", "kind")
_GAPS = {
    "not_one_attempt": "This accounting entry does not identify one physical model request.",
    "receipt_only": "A usage receipt was saved, but no request body was recorded for it.",
    "not_linked": "This attempt has no linked saved request body.",
    "not_recorded": "No compatible saved request body was recorded for this attempt.",
    "unavailable": "The linked request body is no longer available.",
    "evidence_unavailable": "The saved request could not be located right now. Try again later.",
    "over_limit": "The saved request is too large to open in this reader.",
    "manifest_over_limit": "The saved request record is too large to open in this reader.",
}
_ROLE_LABELS = {"system": "System", "developer": "Developer", "user": "User", "assistant": "Ouroboros",
                "tool": "Tool result", "function": "Tool result", "model": "Model"}
_TOOL_FIELDS = ("type", "name", "input_schema", "parameters", "format", "strict")
_REASONING_FIELDS = frozenset({"reasoning", "reasoning_content", "reasoning_details", "thinking", "encrypted_content",
                              "signature", "thought", "thought_signature", "thoughtSignature"})


def _private_block(block: dict) -> bool:
    # A replayed detail inside a result can stand alone, outside reasoning_details.
    return route_only_block(block) or str(block.get("type") or "").lower().startswith("reasoning.")


def _check_text(value: str, *, size: int, field: str, required: bool = False) -> None:
    if not isinstance(value, str) or len(value) > size or (required and not value) or "\0" in value:
        raise ValueError(f"Invalid {field}")


def _query_key(terms: list[str]) -> str:
    return hashlib.sha256(" ".join(terms).encode("utf-8", errors="surrogatepass")).hexdigest()


def _cursor(row, key: str) -> str:
    payload = (*_anchor(row), key)
    return base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode().rstrip("=")


def _anchor(row) -> tuple[int, int]:
    # seq_first is immutable and unique (usage_store). A cursor is not an
    # opaque channel: never embed the last scanned row's private metadata.
    return row["position"], row["seq_first"]


def _cursor_anchor(cursor: str, key: str) -> tuple[int, int]:
    try:
        packed = base64.b64decode(cursor + "=" * (-len(cursor) % 4), altchars=b"-_", validate=True)
        position, seq, cursor_key = json.loads(packed)
        if (type(position) is not int or not 0 < position < _FIRST_ROW or type(seq) is not int
                or not 0 < seq <= _FIRST_ROW or key != cursor_key):
            raise ValueError
    except (ValueError, TypeError, binascii.Error, RecursionError):
        raise ValueError("Invalid request history cursor") from None
    return position, seq


def _page(drive: Path, anchor: tuple[int, int] | None) -> list:
    with _open_ledger(drive) as txn:
        position = anchor[0] if anchor is not None else _FIRST_ROW
        if anchor is not None:
            row = txn.conn.execute("SELECT seq_first FROM attempts WHERE rowid=?", (position,)).fetchone()
            if row is None or row["seq_first"] != anchor[1]:
                raise ValueError("Request history changed; open the list again")
        return txn.conn.execute(_PAGE_SQL, (position, _SCAN_SIZE)).fetchall()


def _open_ledger(drive: Path):
    if not (drive / usage_store.STORE_REL).is_file():
        raise usage_store.UsageAccountingError("The request history store is unavailable")
    # The existing request reader uses this same no-import, no-handoff inspection lease.
    return context_attempt_reader._inspect(drive)


def _metadata(row, secrets: tuple[str, ...], known: dict) -> dict:
    """One projection for search, labels and selection, before folding case or clipping.

    Compute repeat strings (especially the model, task and category) once in this
    bounded scan. Even a legacy ID unsafe to display can be selected by its ledger
    coordinates; reserve the '~' namespace so no literal ID can alias that address.
    """
    values = [str(row[key] or "") for key in _METADATA]
    missing = list(dict.fromkeys(value for value in values if value not in known))
    if missing:
        known.update(zip(missing, redaction._call_projection(missing, secrets).value))
    shown = {**row, **{key: known[value] for key, value in zip(_METADATA, values)}}
    # Do not infer success from a settled bill or failure from a cut stream.
    if row["physical_failure"] or row["model_outcome"] == "failed":
        outcome, _, _ = _response_outcome(row["provider"], shown, recorded=False)
        shown["incident"] = {"failed_calls": "Failed", "unresolved_calls": "Outcome unknown"}.get(outcome, "")
    call = shown["attempt_id"]
    if call != row["attempt_id"] or call.startswith("~") or len(call) > 512 or "\0" in call or not call:
        shown["attempt_id"] = f"~{row['position']}:{row['seq_first']}"
    return shown


def _lookup(drive: Path, item_id: str):
    with _open_ledger(drive) as txn:
        if item_id.startswith("~"):
            if not (match := re.fullmatch(r"~([0-9]{1,19}):([0-9]{1,19})", item_id)):
                return None
            coords = tuple(map(int, match.groups()))
            return txn.conn.execute(_POSITION_SQL, coords).fetchone() if max(coords) <= _FIRST_ROW else None
        return txn.conn.execute(_ITEM_SQL, (item_id,)).fetchone()


def _kind(row) -> str:
    kind = row["kind"] or "attempt"
    return {"attempt": "", "subscription_session": "Delegated session", "external_dispatch": "Unmetered dispatch",
            "external_unmetered": "Unmetered dispatch", "legacy_usage": "Legacy record",
            "legacy_metadata": "Legacy record", "legacy_delta": "Legacy record"}.get(kind, "Accounting record")


def _category(row) -> str:
    category = row["category"] or ""
    if category == "task" and (row["parent_task_id"] or row["task_id"] != row["root_task_id"] and row["root_task_id"]):
        return "Subagent"
    if category == "consciousness":
        return "Wake-up"
    if category == "result_review_review":
        return "Result review"
    if category in ("commit_review_review", "plan_review_review"):
        return "Code review" if category == "commit_review_review" else "Plan review"
    return category.replace("_", " ").capitalize() if category else "Unattributed"


def _state(row) -> str:
    ledger = {"reserved": "Reserved", "released": "Released", "dispatched": "Dispatched", "settled": "Ledger settled",
              "unresolved": "Unresolved"}.get(row["state"], "")
    return " · ".join(filter(None, (row.get("incident"), ledger)))


def _matches(row, terms: list[str]) -> bool:
    if not terms:
        return True
    words = [row[field].casefold() for field in _METADATA]
    words.append('#' + row['attempt_id'].casefold())
    words.extend(label.casefold() for label in (_category(row), _kind(row), _state(row)))
    return all(any(term in word for word in words) for term in terms)


def _title(row) -> str:
    return row["model"] or row["provider"] or "Unknown model"


def _list_item(row) -> dict:
    call = row["attempt_id"]
    labels = (f"Entry {row['seq_first']}", _category(row), row["task_id"][:10],
              "ID withheld" if call.startswith("~") else "#" + call[:7], _kind(row), _state(row))
    item = {"id": call, "title": _title(row), "subtitle": " · ".join(filter(None, labels))}
    # These are accounting counters, not a provider receipt. In older rows a
    # normalized zero is indistinguishable from a reported one.
    prompt, cached = row["prompt_tokens"], row["cached_tokens"]
    if type(prompt) is int and prompt > 0:
        item["detail"] = f"Ledger: {prompt:,} input tokens"
        if type(cached) is int and 0 < cached <= prompt:
            item["detail"] += f" · {cached:,} cached"
    if isinstance(at := row["at"], str) and len(at) <= 64:
        try:
            datetime.fromisoformat(at)
        except ValueError:
            pass  # malformed legacy timestamps must not replace the record's title or placement
        else:
            item["ts"] = at
    return item


def list_items(drive: Path, *, query: str = "", cursor: str = "") -> dict:
    """List all usage categories by newest ledger position, matching metadata only.

    Live ledger inserts append and receipts update in place (the same rowid
    ordering as the period reader); imported rows were placed in last-receipt
    order. Read in short keyset chunks, releasing the SQLite lease before
    matching/rendering. A sparse search stops after four chunks (even a page
    without matches can continue); appends do not move the cursor boundary.
    """
    _check_text(query, size=512, field="query")
    _check_text(cursor, size=4096, field="cursor")
    terms = query.casefold().split()
    key = _query_key(terms)
    matched = []
    anchor = _cursor_anchor(cursor, key) if cursor else None
    secrets = redaction.configured_secret_values(strict=True)
    known = {}
    # usage_accounting issues uuid4().hex. Probe its primary key even when
    # the row predates the scan budget. A miss can still match other metadata.
    if not cursor and len(terms) == 1 and re.fullmatch(r"#?[0-9a-f]{32}", terms[0]):
        call = terms[0].removeprefix("#")
        exact = _lookup(drive, call)
        if exact is not None and (shown := _metadata(exact, secrets, known))["attempt_id"] == call:
            return {"items": [_list_item(shown)], "next_cursor": ""}
    more = ''
    for _ in range(4):
        rows = _page(drive, anchor)
        for raw in rows:
            row = _metadata(raw, secrets, known)
            if _matches(row, terms):
                if len(matched) == _PAGE_SIZE:
                    more = _cursor(matched[-1], key)
                    break
                matched.append(row)
        if more or len(rows) < _SCAN_SIZE:
            break
        anchor = _anchor(rows[-1])
    else:
        more = _cursor(rows[-1], key)
    return {"items": [_list_item(row) for row in matched], "next_cursor": more}


def _fence(text: str, lang: str = "json") -> str:
    fence = "`" * (1 + max((len(run[0]) for run in re.finditer(r"`{3,}", text)), default=2))
    return f"{fence}{lang}\n{text}\n{fence}"


def _as_code(value) -> str:
    if isinstance(value, str):
        return _fence(value, "")
    return _fence(json.dumps(value, ensure_ascii=False, indent=2))


class _RequestText:
    """One read's ordered text and display-only redaction state.

    Typed allowlists select message parts and tool schemas; unknown wire fields
    cannot turn into a raw model/transport dump. The producer's masking is
    authoritative for historical values. Reuse the call display scrubber for
    PEM/known current credentials and the tool-specific rules on arguments.
    """

    def __init__(self, secrets: tuple[str, ...]) -> None:
        self.parts: list[str] = []
        self.hidden = False
        self.masked = False
        self.secrets = secrets

    def scrub(self, value, *, tool: str = ""):
        projected = redaction._call_projection(value, self.secrets, tool=tool)
        self.masked |= bool(projected.records) or projected.value != value
        return projected.value

    def text(self, value: str, *, result: bool = False) -> None:
        # The host can append delivery notes after JSON. GigaChat can in
        # turn quote that entire result. Keep ordinary output literal.
        if result and value.lstrip().startswith(("{", "[")):
            raw = value.lstrip()
            try:
                data, end = json.JSONDecoder(object_pairs_hook=unique_tool_fields).raw_decode(raw)
            except DuplicateToolArgument:
                self.omit("Ambiguous tool result not shown")
                return
            except (ValueError, RecursionError):
                pass  # ordinary tool output (e.g. '[INFO] ...')
            else:
                if isinstance(data, dict) and list(data) == ["result"] and isinstance(data["result"], str):
                    self.text(data["result"], result=True)
                    if raw[end:].strip():
                        self.text(raw[end:])
                    return
                shown = self.scrub(self.result_data(data))
                if shown != data:
                    self.parts.append(_as_code(shown))
                    if raw[end:].strip():
                        self.text(raw[end:])
                    return
        self.parts.append(self.scrub(value))

    def omit(self, label: str) -> None:
        self.hidden = True
        self.parts.append(f"*[{label}]*")

    def reference(self, call: dict) -> None:
        for field in ("tool_call_id", "tool_use_id", "call_id", "id"):
            if isinstance(value := call.get(field), str) and value:
                self.parts.append(_as_code({"call": self.scrub(value)}))
                break

    def function(self, call: dict, envelope: dict | None = None) -> None:
        name = call.get("name")
        if not isinstance(name, str) or not name.strip():
            self.omit("Unnamed tool call not shown")
            return
        name = name.strip()
        self.parts.append("**Tool call**\n\n" + _as_code(self.scrub(name)))
        self.reference(envelope or call)
        arguments = call.get("arguments", call.get("input"))
        if arguments is None:
            return
        # A last-key-wins parse could put an earlier hidden value back when
        # preserving whitespace. Use the dispatcher's duplicate check instead.
        try:
            value = load_unique_tool_json(arguments) if isinstance(arguments, str) else arguments
        except (ValueError, RecursionError):
            self.omit("Unparsed tool arguments not shown")
            return
        # The wire normalizer wraps invalid text in {raw: ...}; a retained
        # dispatch may use raw_arguments. Neither is a bounded set of fields.
        if not isinstance(value, dict) or value.keys() in ({"raw"}, {"raw_arguments"}):
            self.omit("Unparsed tool arguments not shown")
            return
        shown = self.scrub(self.result_data(value), tool=name)
        # Keep original spacing only if neither the fields nor the literal
        # argument text need masking (e.g. a configured value spanning fields).
        if isinstance(arguments, str) and shown == value:
            shown = self.scrub(arguments)
        self.parts.append(_as_code(shown))

    def blocks(self, value, *, result: bool = False) -> None:
        sequence = value if isinstance(value, list) else [value]
        for block in sequence:
            if isinstance(block, str):
                self.text(block, result=result)
            elif isinstance(block, dict):
                self.block(block, result=result)
            elif block is not None:
                if result and isinstance(block, (int, float, bool)):
                    self.parts.append(_as_code(block))
                else:
                    self.omit("Unsupported input part not shown")

    def block(self, block: dict, *, result: bool) -> None:
        kind = block.get("type")
        if _private_block(block):
            self.omit("Private reasoning not shown")
        elif kind in (None, "text", "input_text", "output_text") and isinstance(block.get("text"), str):
            self.text(block["text"], result=result)
        elif kind in ("tool_use", "function_call", "custom_tool_call"):
            self.function(block)
        elif kind in ("tool_result", "function_call_output", "custom_tool_call_output"):
            self.parts.append("**Tool result**")
            self.reference(block)
            self.blocks(block.get("content", block.get("output")), result=True)
        elif kind == "refusal" and isinstance(block.get("refusal"), str):
            self.text(block["refusal"])
        elif result and kind is None:
            self.parts.append(_as_code(self.scrub(self.result_data(block))))
        else:
            self.omit("Non-text or unsupported input part not shown")

    def result_data(self, value):
        """Keep structured tool data, but never render a structured private replay field."""
        if isinstance(value, list):
            return [self.result_data(item) for item in value]
        if isinstance(value, dict):
            if _private_block(value):
                self.hidden = True
                return "[Private reasoning not shown]"
            data = {}
            for key, item in value.items():
                if key in _REASONING_FIELDS or custody_private_key(key):
                    self.hidden = True
                else:
                    data[key] = self.result_data(item)
            return data
        return value

    def replay(self, content) -> None:
        """The producer's display stamp can be lost on a cut or route change.

        Unlike decoding a live answer, a private reader cannot assume that an
        unclosed leading thought is ordinary prose. It may span typed parts.
        """
        from ouroboros.llm_local import _code_spans, _split_leading_reasoning

        pieces = []

        def flush() -> bool:
            # Joining adjacent parts keeps a quoted end tag inside code and
            # handles delimiters split between parts. A later part can itself
            # start a private block, even after an earlier visible paragraph.
            text = "".join(pieces)
            pieces.clear()
            if not text:
                return True
            label = "Ambiguous leading text withheld: it may be private reasoning or literal text"
            if not re.match(r"\s*<(think|reasoning)>", text, re.I):
                visible, _ = _split_leading_reasoning(text)
                if visible != text:
                    self.omit(label)
                text = visible
            spans = iter(_code_spans(text)) if "<" in text else iter(())
            span = next(spans, None)
            offset, pending = 0, []
            for tag in re.finditer(r"<(/?)(think|reasoning)>", text, re.I):
                while span and span[1] <= tag.start():
                    span = next(spans, None)
                if span and tag.start() >= span[0]:
                    continue
                if not tag[1]:
                    if not pending:
                        if offset < tag.start():
                            self.text(text[offset:tag.start()])
                        self.omit(label)
                    pending.append(tag[2].lower())
                elif pending and pending[-1] == tag[2].lower():
                    pending.pop()
                    offset = tag.end()
            if not pending and offset < len(text):
                self.text(text[offset:])
            return not pending

        for part in content if isinstance(content, list) else [content]:
            text = part
            if isinstance(part, dict) and part.get("type") in (None, "text", "input_text", "output_text") and not _private_block(part):
                text = part.get("text")
            if isinstance(text, str):
                pieces.append(text)
            elif flush():
                self.blocks(part)
            else:
                return
        flush()

    def row(self, row) -> None:
        if not isinstance(row, dict):
            self.blocks(row)
            return
        if _private_block(row):
            self.omit("Private reasoning not shown")
            return
        role = row.get("role")
        if not isinstance(role, str) or role not in _ROLE_LABELS:
            self.block(row, result=False)
            return
        self.parts.append(f"### {_ROLE_LABELS[role]}")
        if role in ("tool", "function"):
            self.reference(row)
            if isinstance(row.get("name"), str):
                self.parts.append(_as_code(self.scrub(row["name"])))
        content = row.get("content", row.get("parts"))
        echo = row.get('reasoning_content')
        if role in ('assistant', 'model') and not (isinstance(echo, str) and echo.strip()):
            self.replay(content)
        else:
            self.blocks(content, result=role in ("tool", "function"))
        if isinstance(refusal := row.get("refusal"), str):
            self.text(refusal)
        if any(row.get(field) for field in _REASONING_FIELDS):
            self.omit("Private reasoning not shown")
        if isinstance(call := row.get("function_call"), dict):
            self.function(call)
        if isinstance(calls := row.get("tool_calls"), list):
            for call in calls:
                function = call.get("function", call.get("custom")) if isinstance(call, dict) else None
                if isinstance(function, dict):
                    self.function(function, call)
                else:
                    self.omit("Unsupported tool call not shown")
        if row.get("images"):
            self.omit("Non-text input not shown")

    def tools(self, tools) -> None:
        if not isinstance(tools, list):
            self.omit("Unsupported tool definition not shown")
            return
        if tools:
            self.parts.append("### Tools")
        for tool in tools:
            if not isinstance(tool, dict):
                self.omit("Unsupported tool definition not shown")
                continue
            definition = tool.get("function", tool.get("custom", tool))
            if not isinstance(definition, dict):
                self.omit("Unsupported tool definition not shown")
                continue
            if isinstance(description := definition.get("description"), str):
                self.text(description)
            fields = {key: definition[key] for key in _TOOL_FIELDS if key in definition}
            if fields.keys() - {'type'}:
                self.parts.append(_as_code(self.scrub(fields)))
            elif not isinstance(description, str):
                self.omit("Unsupported tool definition not shown")

    def request(self, body: dict) -> bool:
        recognized = False
        # Top-level wire fields are a JSON object; system and instruction fields
        # are the preamble. Ordered message, content and tools arrays stay in order.
        for key in ("system", "instructions"):
            if body.get(key) is not None:
                self.parts.append(f"### {key.capitalize()}")
                self.blocks(body[key])
                recognized = True
        for key in ("messages", "input"):
            if isinstance(rows := body.get(key), list):
                for row in rows:
                    self.row(row)
                recognized = True
            elif isinstance(rows, str):
                self.text(rows)
                recognized = True
            elif rows is not None:
                self.omit("Unsupported request input not shown")
        for key in ("tools", "functions"):
            if body.get(key) is not None:
                self.tools(body[key])
                recognized = True
        return recognized


def read_item(drive: Path, item_id: str) -> dict:
    """Resolve one exact ledger identity; keep missing/withheld evidence visible."""
    _check_text(item_id, size=512, field="request ID", required=True)
    row = _lookup(drive, item_id)
    secrets = redaction.configured_secret_values(strict=True)
    if row is None or (shown := _metadata(row, secrets, {}))["attempt_id"] != item_id:
        raise FileNotFoundError("No such saved request")
    title = _title(shown)
    if not row["task_id"]:
        return {"title": title, "text": "", "notice": "This entry has no recorded task for the request body."}
    try:
        facts, raw = context_attempt_reader.read_attempt(drive, row["task_id"], row["attempt_id"], max_bytes=_REQUEST_BYTES)
        if raw is None:
            return {"title": title, "text": "", "notice": _GAPS.get(facts["body"], _GAPS["not_recorded"])}
        body = json.loads(raw)
        del raw
        view = _RequestText(secrets)
        if not isinstance(body, dict) or not view.request(body):
            return {"title": title, "text": "", "notice": "This saved request uses an unsupported input format."}
    except (OSError, ValueError, EOFError, zlib.error, RecursionError):
        # Don't pass internal paths, corrupt bytes or provider failure text to the page.
        return {"title": title, "text": "", "notice": "The saved request could not be read or verified."}
    exclusions = facts.get("host_exclusions")
    classes = {row.get("class") for row in exclusions if isinstance(row, dict)} if isinstance(exclusions, list) else set()
    notice = ["Saved request input, not a receipt of what the provider received."]
    if view.masked or "secret_redaction" in classes:
        notice.append("Some values were masked.")
    if view.hidden or "provider_native_custody" in classes:
        notice.append("Private reasoning, non-text or unsupported input may be omitted.")
    if not view.parts:
        notice.append("No readable input text was recorded.")
    return {"title": title, "text": "\n\n".join(view.parts), "notice": " ".join(notice)}
