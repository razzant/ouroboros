"""Read the exact foreign custody list linked from a health invariant."""

import json
import re


def _foreign_source(root, text):
    from ouroboros.tools.query_data import _query_data
    from ouroboros.tools.registry import ToolContext

    pointer = re.search("query_data\\(op='blob', sha256='([a-f0-9]{64})'\\)", text)
    assert pointer
    reply = json.loads(_query_data(ToolContext(repo_dir=root, drive_root=root, task_id="reader"),
                                  op="blob", sha256=pointer.group(1)))
    assert reply["status"] == "ok"
    return reply["data"]
