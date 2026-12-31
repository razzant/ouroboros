"""What the sender of a queued act reads: the letters its refusals brought back, and the rows that tell its landings."""
from types import SimpleNamespace


def returned(root, sender):
    """The letters refused acts brought back to their sender's mailbox, in order."""
    from ouroboros.owner_mailbox import drain_owner_entries

    return [row["text"] for row in drain_owner_entries(root, sender)
            if (row.get("work_attention") or {}).get("kind") == "act_refused"]


def told(root, ctx):
    """The lines its next model boundary adds about recorded acts."""
    from ouroboros.routing_wait import append_routing_receipts

    messages = []
    append_routing_receipts(SimpleNamespace(tools=SimpleNamespace(_ctx=ctx), messages=messages, drive_root=root))
    return [line for message in messages for line in message["content"].splitlines() if line.startswith("- ")]
