"""The lead instruction and its delivery fact, shared by tool schemas and send receipts.

Only the host's own description of the chronicle tool, where the host delivered it, proves delivery: a schema of
the final host projection, or the host's own entry for it in the built-in subsection of the connections map the
request's verified layout locates in the sent text (an MCP tool of the same short name proves nothing), or a
tool result of this request whose producer rendered that schema in its own reply (``enable_tools``, a schema-only read,
the gateway's schema note) and recorded it typed (``LEAD_FACT``), delivered whole and read back as recorded. For an
external engine that projection is what is handed to its interface; its own internal transformations are unobserved.
No instruction in messages proves this fact.
"""
import logging
from collections.abc import Iterable, Mapping

log = logging.getLogger(__name__)

LEAD_RULE_VERSION = 1
LEAD_FACT = "chronicle_lead_rule"
LEAD_RULE = (
    "A note's, page's or part's first sentence is its lead, my shortest telling of it: "
    "in a tight window my later self and my other foci read that sentence in place of "
    "the record, so it says what the record holds, settled and left open."
)


def shows_lead_rule(schema) -> bool:
    """Whether a rendered schema is the host's chronicle tool carrying the current rule in its description."""
    return (isinstance(schema, Mapping) and schema.get("name") == "chronicle_write"
            and LEAD_RULE in str(schema.get("description") or ""))


def lead_fact(schemas: Iterable) -> dict:
    """The typed fact a producer that rendered these schemas in its reply publishes in its result's ``meta``."""
    return {LEAD_FACT: LEAD_RULE_VERSION} if any(shows_lead_rule(schema) for schema in schemas) else {}


def delivered_lead_rule(candidate: Mapping, layout: Iterable = (), rows: Iterable = ()) -> int | None:
    """The revision delivered by this attempt, or None; missing delivery never forbids a write. ``layout``: the
    request's ``context_assembly_trace.verified_layout``; ``rows``: its bound rows (``contribution_input``)."""
    projections = [candidate]
    for event in candidate.get("events") or ():
        if isinstance(event, Mapping):
            projections.extend(event[key] for key in ("setup", "session") if isinstance(event.get(key), Mapping))
    for projection in projections:
        schemas = [*(projection.get("tools") or ()), *(projection.get("functions") or ())]
        for tool in schemas:
            if not isinstance(tool, Mapping):
                continue
            if "functionDeclarations" in tool:
                schemas.extend(tool["functionDeclarations"])
            if shows_lead_rule(tool.get("function") or tool.get("custom") or tool):
                return LEAD_RULE_VERSION
    try:
        return LEAD_RULE_VERSION if _in_connections(candidate, layout) or _in_schema_reply(rows) else None
    except Exception:  # an unreadable layout or row proves nothing and never stops the seal
        log.debug("Block B or schema-reply lead delivery not read", exc_info=True)
        return None


def _in_schema_reply(rows: Iterable) -> bool:
    """Whether a tool row of this request carries the producer's fact and still reads back as recorded: the same
    call occurrence, the same delivered text (``read_tool_result_record``); the fact is kept only for a whole view."""
    from ouroboros.tool_result_record import read_tool_result_record

    return any(isinstance(row, Mapping) and row.get("role") == "tool"
               and (record := read_tool_result_record(row))["state"] == "recorded"
               and record["facts"].get(LEAD_FACT) == LEAD_RULE_VERSION for row in rows or ())


def _in_connections(candidate: Mapping, layout: Iterable) -> bool:
    """Whether a located block's connections map, in its own range of the sent text, holds the tool's entry among
    its built-in subsection's entries (``tool_connections.builtin_entries``); a block not located proves nothing."""
    from ouroboros.context_assembly_trace import located_text
    from ouroboros.tool_connections import builtin_entries, builtin_entry

    entry = builtin_entry("chronicle_write", LEAD_RULE)
    for block in layout or ():
        groups = [g for g in (block.get("groups") or () if isinstance(block, Mapping) else ()) if isinstance(g, Mapping)
                  and g.get("family") == "connections" and type(g.get("start")) is type(g.get("chars")) is int]
        text = located_text(candidate, block) if groups else None
        if text is not None and any(line.startswith(entry) for g in groups
                                    for line in builtin_entries(text[g["start"]:g["start"] + g["chars"]])):
            return True
    return False
