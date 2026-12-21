"""Plan-organ calls shared by its handler and review-history consumer tests."""
import json

from ouroboros.tools import plan_review as pr
from ouroboros.tools.tool_result import _install_tool_result_sidecar, _published_tool_result, _restore_tool_result_sidecar


def _reply(prose="", objections=(), withdrawn=()):
    return json.dumps({"prose": prose, "objections": [{"id": i, "text": t} for i, t in objections],
                       "withdrawn": [{"id": i, "why": w} for i, w in withdrawn]})


def _call(ctx, **kw):
    """The handler under the registry's result sidecar: ``(text, typed ToolResult)``."""
    sentinel = object()
    token = _install_tool_result_sidecar(ctx, sentinel)
    try:
        text = pr._handle_plan_task(ctx, **kw)
        result = _published_tool_result(ctx, sentinel)
    finally:
        _restore_tool_result_sidecar(token)
    assert result is not sentinel, "the handler must publish a typed result"
    return text, result


def _write(ctx, **over):
    fields = {"goal": "Ship the deck", "plan": "Outline first, then draft each slide.",
              "done_when": [{"id": "c1", "claim": "exactly 5 slides", "support": "count them"}], "affected_paths": []}
    fields.update(over)
    return _call(ctx, **fields)


def plan_with_open_and_withdrawn_objections(harness):
    """A real recorded council that leaves the export objection open and withdraws the title objection."""
    ctx = harness.make_ctx()
    sub = harness.install({'s1': _reply('Two gaps.', objections=[('o1', 'no export path'), ('o2', 'no title slide')]),
                           's2': _reply('Fine.'), 's3': _reply('Fine.')})
    _write(ctx, ask='council')
    sub.answers['s1'] = _reply('The title is there now.', withdrawn=[('o2', 'revision 2 added a title slide')])
    _call(ctx, plan='Outline first, add a title slide, then draft each slide.', ask=['s1'], message='title added')
    return ctx
