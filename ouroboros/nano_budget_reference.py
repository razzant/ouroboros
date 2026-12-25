"""Public mixed-language fixture derived from the Nano CI pins, not a frame size or a runtime estimate."""
from hashlib import sha256

MIXED = 'Память ёлки: quick brown fox. {"value":"Жук/JSON","ok":true,"n":17} — déja vu; 🧪'
LEXICAL_COUNT = 35

# Tuples in order: (unframed tokenizer count's family, chat tokens, UTF-8 render SHA-256).
# Generated from both pinned tokenizer.json / chat_template.jinja pairs in nano_reference_capacity.MODELS.
_CHAT = {
    False: {
        (308, "cde921bea87c681dfa5c4421c4130d5dc979537e1233fe0ae83f4e4243671324"): "qwen35",
        (99, "f099eb3ab4065a197277e28a8918fd88cf4b3f57316a5dee66466ba9379ff899"): "gemma4",
    },
    True: {
        (306, "59b49ef7b0381e2c2bb201c99fd2679e9b674d690c574781c396655b3888385d"): "qwen35",
        (97, "79dc512ca9badee6645855469f5fb1a16ce46472f87b946717a566065c94d924"): "gemma4",
    },
}


def web_reference_ingress():
    """The Nano reference sender, never a reading of the owner's browser or its history."""
    from ouroboros.client_surface import normalize_client_surface

    stamp = "2026-01-01T00:00:00+00:00"
    surface = normalize_client_surface({"ua": "Synthetic Web Main sizing probe", "pywebview": False,
        "narrow_layout": False, "coarse_pointer": False, "viewport": {"w": 1440, "h": 900},
        "interface_size": 100, "device_pixel_ratio": 1, "captured_at": stamp, "timezone": "UTC"})
    return {"source": "web", "origin_suppressed": True, "client_surface": {**surface, "received_at": stamp}}


def probe(model, thinking):
    return {"model": model, "messages": [{"role": "system", "content": "Keep the owner’s words."},
                                         {"role": "user", "content": MIXED}],
            "tools": [{"type": "function", "function": {"name": "check", "description": "Read a value.",
                       "parameters": {"type": "object", "properties": {"text": {"type": "string"}},
                                      "required": ["text"]}}}],
            "tool_choice": "auto", "chat_template_kwargs": {"enable_thinking": thinking}}


def identify(thinking, lexical, rendered, count):
    """Both the mixed vocabulary count and the tool-aware chat render must match without tolerance."""
    if lexical != LEXICAL_COUNT or type(count) is not int or not isinstance(rendered, str):
        return None
    return _CHAT[thinking].get((count, rendered))


def prompt_sha(prompt):
    return sha256(prompt.encode()).hexdigest()
