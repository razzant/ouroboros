"""Which host command an owner's message is, or none: the one grammar every door asks.

A command is the whole message: its word and the words it knows. Any other text that begins with ``/``, a path, a
file name or a sentence, is dialogue. Reading a command grants nothing: each door still decides who may give one.
The page reads the same grammar in ``web/modules/owner_commands.js``, and ``tests/fixtures/owner_commands.json``
holds both sides to one table.
"""
from __future__ import annotations

import re
from typing import NamedTuple

# Emergency Stop alone takes its word with anything after it: only a name that goes on, as in ``/panicc`` or
# ``/panic-report.txt``, makes it another word. A key slipped after it (``/panic-``) does not.
_PANIC = re.compile(r"/panic(?!\w|[/\\.-]\w)", re.IGNORECASE)
_SWITCH = {"on": "on", "start": "on", "1": "on", "off": "off", "stop": "off", "0": "off"}
_ACTIONS = {"/bg": {"": "status", "status": "status", **_SWITCH},
            "/evolve": {"": "on", "pause": "off", **_SWITCH}}  # its button in the app says Pause


class OwnerCommand(NamedTuple):
    name: str = ""  # "/panic", "/restart", "/status", "/review", "/bg" or "/evolve"; "" is dialogue
    action: str = ""  # of /bg and /evolve: "on" or "off", or /bg's "status"
    words: str = ""  # an Evolution objective or a reviewer's id, as typed


DIALOGUE = OwnerCommand()


def message_command(text: object, transport: object = None) -> OwnerCommand:
    """``read_command`` of a message as its ``transport`` delivered it: a text my human forwarded is another's and
    orders nothing, except Panic, which stops whoever wrote it."""
    from ouroboros.places import forwarded_message

    command = read_command(text)
    forwarded = forwarded_message(transport.get("message")) if isinstance(transport, dict) else False
    return DIALOGUE if forwarded and command.name != "/panic" else command


def read_command(text: object) -> OwnerCommand:
    """The command these words are, else ``DIALOGUE``."""
    said = str(text or "").strip().strip("\ufeff").strip()  # a pasted byte order mark is a blank, as in the page
    if _PANIC.match(said):
        return OwnerCommand("/panic")
    name, first, rest = (said.split(None, 2) + ["", "", ""])[:3]
    name = name.lower()
    if name in ("/restart", "/status"):
        return DIALOGUE if first else OwnerCommand(name)
    if name == "/review":
        return DIALOGUE if rest else OwnerCommand(name, words=first)
    action = _ACTIONS.get(name, {}).get(first.lower())
    if not action or rest and (name, action) != ("/evolve", "on"):  # only Evolution's start takes an objective
        return DIALOGUE
    return OwnerCommand(name, action, rest)
