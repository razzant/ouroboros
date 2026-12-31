"""One grammar of host commands: a command is a whole message, and any other text that begins with a slash is words."""
import json
from pathlib import Path

import pytest

from ouroboros.owner_commands import read_command

CASES = json.loads((Path(__file__).parent / "fixtures/owner_commands.json").read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("text,name,action,words", CASES, ids=[json.dumps(case[0]) for case in CASES])
def test_the_host_reads_the_shared_table(text, name, action, words):
    """The page reads the same table (web/tests/owner_commands.test.js)."""
    assert tuple(read_command(text)) == (name, action, words)
