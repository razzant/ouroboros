"""The words of compact_context change; every typed binding and required field survives."""
import hashlib
import json

from ouroboros.tools.compact_context import get_tools
from ouroboros.tool_policy import select_tool_schemas


def _types(value):
    if isinstance(value, dict):
        return {k: _types(v) for k, v in value.items() if k != 'description'}
    return [_types(v) for v in value] if isinstance(value, list) else value


def test_every_typed_binding_survives_a_change_of_words():
    schema = get_tools()[0].schema
    digest = hashlib.sha256(json.dumps(_types(schema), sort_keys=True).encode()).hexdigest()
    # The typed shape changed once: #4050 (22.11.2026) added the public ``fold_last_n`` argument (integer, minimum 1).
    # Words are prose: no rewrite of them moves this digest. Their size has one bound, the narrowest route's: there a
    # tool past it loses its longest field text, which is the one that says what a note must keep
    # (``test_openai_chat_custom_contract.test_a_tool_that_reaches_the_narrowest_route_whole_never_outgrows_it``).
    assert digest == 'b9663aeef5fdafa760ce678dad3b184033fc9ad521761d0b199829a5a779fb43'


def test_compact_tool_stays_in_nano_and_low_max_keep_the_permitted_envelope():
    schemas = [dict(type='function', function=get_tools()[0].schema),
               dict(type='function', function=dict(name='read_file', parameters={'type': 'object'}))]
    for mode in ('max', 'low'):
        assert list(select_tool_schemas(schemas, context_mode=mode).schemas) == schemas
    assert 'compact_context' in {s['function']['name'] for s in select_tool_schemas(schemas, context_mode='nano').schemas}
