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

_PAGE_SIZE = 40
_SCAN_SIZE = 512
_REQUEST_BYTES = 64 * 1024 * 1024
_FIRST_ROW = 2**63 - 1
_LIST_COLUMNS = """
    rowid AS position, seq_first, attempt_id, task_id, root_task_id, parent_task_id,
    kind, category, source, model, provider, state, prompt_tokens, cached_tokens,
    COALESCE(ts_reserved, ts_dispatched, ts_final, ts_last) AS at,
    (json_type(extra, '$.physical_failure')='object' OR json_extract(extra, '$.model_response.outcome')='failed') AS failed
"""
_PAGE_SQL = f"SELECT {_LIST_COLUMNS} FROM attempts WHERE rowid<? ORDER BY rowid DESC LIMIT ?"
_ITEM_SQL = f"SELECT {_LIST_COLUMNS} FROM attempts WHERE attempt_id=?"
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
                              "signature", "thought_signature", "thoughtSignature"})


def _check_text(value: str, *, size: int, field: str, required: bool = False) -> None:
    if not isinstance(value, str) or len(value) > size or (required and not value) or "\0" in value:
        raise ValueError(f"Invalid {field}")


def _query_key(terms: list[str]) -> str:
    return hashlib.sha256(" ".join(terms).encode("utf-8", errors="surrogatepass")).hexdigest()


def _cursor(row, key: str) -> str:
    payload = (*_anchor(row), key)
    return base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode().rstrip("=")


def _anchor(row) -> tuple[int, int, str]:
    return row["position"], row["seq_first"], row["attempt_id"]


def _cursor_anchor(cursor: str, key: str) -> tuple[int, int, str]:
    try:
        packed = base64.b64decode(cursor + "=" * (-len(cursor) % 4), altchars=b"-_", validate=True)
        position, seq, attempt, cursor_key = json.loads(packed)
        if (type(position) is not int or not 0 < position < _FIRST_ROW or type(seq) is not int
                or not isinstance(attempt, str) or key != cursor_key):
            raise ValueError
    except (ValueError, TypeError, binascii.Error, RecursionError):
        raise ValueError("Invalid request history cursor") from None
    return position, seq, attempt


def _page(drive: Path, anchor: tuple[int, int, str] | None) -> list:
    with _open_ledger(drive) as txn:
        position = anchor[0] if anchor is not None else _FIRST_ROW
        if anchor is not None:
            row = txn.conn.execute("SELECT seq_first, attempt_id FROM attempts WHERE rowid=?", (position,)).fetchone()
            if row is None or (row["seq_first"], row["attempt_id"]) != anchor[1:]:
                raise ValueError("Request history changed; open the list again")
        return txn.conn.execute(_PAGE_SQL, (position, _SCAN_SIZE)).fetchall()


def _open_ledger(drive: Path):
    if not (drive / usage_store.STORE_REL).is_file():
        raise usage_store.UsageAccountingError("The request history store is unavailable")
    # The existing request reader uses this same no-import, no-handoff inspection lease.
    return context_attempt_reader._inspect(drive)


def _kind(row) -> str:
    kind = row["kind"] or "attempt"
    return {"attempt": "", "subscription_session": "Delegated session", "external_dispatch": "Unmetered dispatch",
            "legacy_metadata": "Legacy record", "legacy_delta": "Legacy record"}.get(kind, "Accounting record")


def _category(row) -> str:
    category = row["category"] or ""
    if category == "task" and (row["parent_task_id"] or row["task_id"] != row["root_task_id"] and row["root_task_id"]):
        return "Subagent"
    if category == "consciousness":
        return "Wake-up"
    if category in ("commit_review_review", "plan_review_review"):
        return "Code review" if category == "commit_review_review" else "Plan review"
    return category.replace("_", " ").capitalize() if category else "Unattributed"


def _state(row) -> str:
    ledger = {"reserved": "Reserved", "released": "Released", "dispatched": "Dispatched", "settled": "Settled",
              "unresolved": "Unresolved"}.get(row["state"], "")
    return " · ".join(filter(None, ("Failed" if row["failed"] else "", ledger)))


def _matches(row, terms: list[str]) -> bool:
    if not terms:
        return True
    fields = ("model", "provider", "task_id", "root_task_id", "parent_task_id", "attempt_id", "category", "source", "at",
              "state", "kind")
    words = [str(row[field] or "").casefold() for field in fields]
    words.append('#' + row['attempt_id'].casefold())
    words.extend(label.casefold() for label in (_category(row), _kind(row), _state(row)))
    return all(any(term in word for word in words) for term in terms)


def _title(row) -> str:
    return str(redaction.redact_projection(row["model"] or row["provider"] or "Unknown model").value)


def _list_item(row) -> dict:
    task = str(redaction.redact_projection(row['task_id'] or '').value)
    call = row['attempt_id']
    item = {"id": call, "title": _title(row),
            "subtitle": " · ".join(filter(None, (_category(row), task[:10], '#' + call[:7], _kind(row), _state(row))))}
    prompt, cached = row["prompt_tokens"], row["cached_tokens"]
    if type(prompt) is int and prompt >= 0:
        item["detail"] = f"{prompt:,} input tokens"
        if type(cached) is int and 0 <= cached <= prompt and prompt:
            item["detail"] += f" · {cached / prompt:.0%} cached"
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
    more = ''
    for _ in range(4):
        rows = _page(drive, anchor)
        for row in rows:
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

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.hidden = False
        self.masked = False
        self.secrets = redaction.configured_secret_values()

    def scrub(self, value, *, tool: str = ""):
        projected = redaction._call_projection(value, self.secrets, tool=tool)
        self.masked |= bool(projected.records)
        return projected.value

    def text(self, value: str) -> None:
        self.parts.append(self.scrub(value))

    def omit(self, label: str) -> None:
        self.hidden = True
        self.parts.append(f"*[{label}]*")

    def function(self, call: dict) -> None:
        name = call.get("name")
        name = name if isinstance(name, str) else ""
        self.parts.append("**Tool call**" + ("\n\n" + _as_code(self.scrub(name)) if name else ""))
        arguments = call.get("arguments", call.get("input"))
        if arguments is None:
            return
        value = arguments
        if isinstance(arguments, str):
            try:
                value = json.loads(arguments)
            except (ValueError, RecursionError):
                hidden = redaction._omitted_unparsed(name, arguments)
                if hidden is not None:
                    self.masked = True
                    self.parts.append(_as_code(hidden))
                    return
        shown = self.scrub(value, tool=name)
        # Do not reserialize an unchanged provider argument string (including whitespace).
        self.parts.append(_as_code(arguments if shown == value else shown))

    def blocks(self, value, *, result: bool = False) -> None:
        sequence = value if isinstance(value, list) else [value]
        for block in sequence:
            if isinstance(block, str):
                self.text(block)
            elif isinstance(block, dict):
                self.block(block, result=result)
            elif block is not None:
                if result and isinstance(block, (int, float, bool)):
                    self.parts.append(_as_code(block))
                else:
                    self.omit("Unsupported input part not shown")

    def block(self, block: dict, *, result: bool) -> None:
        kind = block.get("type")
        if route_only_block(block):
            self.omit("Private reasoning not shown")
        elif kind in (None, "text", "input_text", "output_text") and isinstance(block.get("text"), str):
            self.text(block["text"])
        elif kind in ("tool_use", "function_call", "custom_tool_call"):
            self.function(block)
        elif kind in ("tool_result", "function_call_output", "custom_tool_call_output"):
            self.parts.append("**Tool result**")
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
            if route_only_block(value):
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

    def replay_part(self, part):
        from ouroboros.llm_local import _split_leading_reasoning

        text = part.get('text') if isinstance(part, dict) else part
        if not isinstance(text, str) or route_only_block(part):
            return part
        visible, _ = _split_leading_reasoning(text)
        if visible == text:
            return part
        self.omit('Ambiguous leading text withheld: it may be private reasoning or literal text')
        return {**part, 'text': visible} if isinstance(part, dict) else visible

    def row(self, row) -> None:
        if not isinstance(row, dict):
            self.blocks(row)
            return
        if route_only_block(row):
            self.omit("Private reasoning not shown")
            return
        role = row.get("role")
        if not isinstance(role, str) or role not in _ROLE_LABELS:
            self.block(row, result=False)
            return
        self.parts.append(f"### {_ROLE_LABELS[role]}")
        content = row.get("content", row.get("parts"))
        echo = row.get('reasoning_content')
        if role in ('assistant', 'model') and not (isinstance(echo, str) and echo.strip()):
            # A cut or a change of route can remove tool_calls and the producer's
            # display stamp, or wrap the retained text in a typed block.
            if isinstance(content, list):
                content = [self.replay_part(part) for part in content]
            else:
                content = self.replay_part(content)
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
                    self.function(function)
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
    with _open_ledger(drive) as txn:
        row = txn.conn.execute(_ITEM_SQL, (item_id,)).fetchone()
    if row is None:
        raise FileNotFoundError("No such saved request")
    title = _title(row)
    if not row["task_id"]:
        return {"title": title, "text": "", "notice": "This entry has no recorded task for the request body."}
    try:
        facts, raw = context_attempt_reader.read_attempt(drive, row["task_id"], item_id, max_bytes=_REQUEST_BYTES)
        if raw is None:
            return {"title": title, "text": "", "notice": _GAPS.get(facts["body"], _GAPS["not_recorded"])}
        body = json.loads(raw)
        del raw
        view = _RequestText()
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
