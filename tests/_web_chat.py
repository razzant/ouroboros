"""The web composer's frame through the socket's own acceptance, shared by chat and attachment tests."""
from __future__ import annotations


def _web_bridge(tmp_path, monkeypatch):
    from ouroboros.gateway import ws
    from supervisor import message_bus

    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ws, "DATA_DIR", tmp_path)
    bridge = message_bus.LocalChatBridge()
    echoes = []
    bridge._broadcast_fn = echoes.append
    return bridge, echoes


def _send_web(bridge, text, uploads, cmid="cm-1", shown=None, **extra):
    """One composer frame through the socket's own acceptance (``ws._accept_with_attachments``). ``shown``: the
    frame's ``attachment_recipient``, the model its capsule showed at Send, as the socket maps it."""
    from ouroboros.gateway import ws

    frame = [{"filename": item["filename"], "display_name": item["display_name"], "mime": item["mime"]}
             for item in uploads]
    metadata = {"chat_attachment_uploads": ws._chat_attachment_uploads(frame),
                **({"attachment_recipient_shown": shown} if shown is not None else {})}
    send_kwargs = dict(broadcast=True, sender_session_id="s", client_message_id=cmid, chat_id=1,
                       task_metadata=metadata, **extra)
    if frame:
        ws._accept_with_attachments(bridge, text, send_kwargs, frame)
    else:
        bridge.ui_send(text, **send_kwargs)
