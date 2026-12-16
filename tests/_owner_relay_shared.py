"""A work's context as the relay and carriage suites build it: a teller or a receiver on one drive, in Main.

A suite that relays or carries my human's rows imports it from here, never from another test module
(docs/development/02-naming-and-boundaries.md).
"""
from __future__ import annotations

from types import SimpleNamespace


def context(tmp_path, row=None):
    from ouroboros.project_dialogue import build_owner_message_ref
    metadata = {} if row is None else {"origin_message_ref": build_owner_message_ref(
        chat_id=row["chat_id"], client_message_id=row["client_message_id"], ts=row["ts"], text=row["text"])}
    return SimpleNamespace(task_id="teller", drive_root=tmp_path, budget_drive_root=tmp_path,
                           current_chat_id=1, task_metadata=metadata, pending_events=[], event_queue=None,
                           drive_logs=lambda: tmp_path / "logs")


def _carried_entry(canonical, drive, member, quote, *, went_to="", teller="root", earlier_ref=""):
    """One host-carried relay entry as the carriage writes it (``owner_relay._carry_to_member``)."""
    from ouroboros.owner_relay import write_relay

    address = quote["source"]["address"]
    return write_relay(drive, member, relay_id=f"{'carry-context' if went_to else 'carry'}:{address}", note="",
                       quotes=[quote], chat_id=1, teller_task_id=teller, canonical_root=canonical,
                       host_carried={"went_to": went_to, **({"earlier_ref": earlier_ref} if earlier_ref else {})})


def _helper(drive, task_id="helper"):
    from ouroboros.tools.registry import ToolContext
    ctx = ToolContext(repo_dir=drive, drive_root=drive, task_id=task_id)
    ctx.task_metadata = {"delegation_role": "subagent", "root_task_id": "root", "parent_task_id": "root"}
    ctx._owner_directives = []
    return ctx


def _nanny_owner_input(root, data, name):
    from ouroboros import owner_words
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.chat_uploads import claim_refs, store_upload

    _, upload = store_upload(data, name, data_dir=root)
    claim_refs([upload], root)
    # These by-value rows model old dialogue with a repeated client id. The
    # current chat ingress itself would deduplicate a repeated client id.
    row = {"chat_id": 1, "direction": "in", "ts": "2026-10-01T00:00:00Z", "text": "Check the totals.",
           "client_message_id": "same-client-id", "attachments": [upload]}
    address = format_address(row_address(row))
    words = owner_words._chat_words(row, key=address, carrier="room", source="room_message", root=root)
    return row, address, words, upload


def _nanny_owner_view(ctx, rows):
    from ouroboros import owner_words

    opening = owner_words.render_owner_words(rows, audience="child")
    system = {"role": "system", "content": [{"type": "text", "text": opening}]}
    view = SimpleNamespace(spec=SimpleNamespace(role="nanny"), owner_words=opening, owner_words_sources={"rows": rows})
    core = SimpleNamespace(memory_view=view, section_task_id=ctx.task_id, dynamic_head_sections=(), dynamic_head_text="")
    projection = SimpleNamespace(system_message=lambda: system, memory_facts={})
    ctx.context_fit_plan = SimpleNamespace(core=core, initial_mode="full", projection=lambda _: projection)
    return system
