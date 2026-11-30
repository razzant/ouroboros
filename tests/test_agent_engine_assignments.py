import pytest

from ouroboros.configured_subagents import SUBAGENTS_SETTING, roster_save_error
from ouroboros.gateway.owner_settings import settings_roster_error
from ouroboros.remote_placement import COMPUTERS_KEY


@pytest.mark.parametrize('kind,target', [('agent_session', 'codex=gpt-6'),
                                          ('api_model', 'claudexor::codex=gpt-6')])
def test_agent_engine_assignments_are_part_of_the_saved_roster_judgement(kind, target):
    roster = {'enabled': True, 'items': [
        {'subagent_id': name, 'route': {'kind': kind, 'target_id': target}, 'recommended_use': ''}
        for name in ('first', 'second')
    ]}
    places = {'first': 'build-box', 'second': 'test-box'}
    assert not roster_save_error(roster, {}, {COMPUTERS_KEY: places})
    stored = {SUBAGENTS_SETTING: roster, COMPUTERS_KEY: places}
    assert not settings_roster_error(roster, stored, {})
    common = {COMPUTERS_KEY: {'first': 'build-box', 'second': 'build-box'}}
    assert 'same engine' in settings_roster_error(roster, stored, common)
    twins = {**roster, 'items': [{**item, 'review_eligible': True} for item in roster['items']]}
    assert not settings_roster_error(twins, stored, common)
