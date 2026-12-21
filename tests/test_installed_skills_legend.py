"""The Installed Skills section names a skill's own doors only (#4831).

A script skill's ``skill_exec`` entry is configuration and stays on its card. Which extension tools a focus can call,
and through which door, is told by that focus's own Connections map and tool list: the section reads the same whatever
this process registered, so it never points a helper, a Presence turn or a voice call at tools it does not have.
"""
from types import SimpleNamespace

from ouroboros.context_sections import _build_installed_skills_section


def _section(monkeypatch, tmp_path, rows):
    monkeypatch.setattr('ouroboros.skill_loader.summarize_skills', lambda *_: {'skills': rows})
    return _build_installed_skills_section(SimpleNamespace(drive_root=tmp_path), skills=[])


def _rows(surfaces):
    extension = dict(name='unix_computer_use', enabled=True, executable_review=True, type='extension', version='0.5.2',
                     review_status='pending', description='Desktop tools.', when_to_use='When asked.',
                     tool_surfaces=[{'name': f'ext_19_r_unix_computer_use_{n}'} for n in surfaces])
    script = dict(name='script_tool', enabled=True, executable_review=True, type='script', version='1',
                  review_status='pass', description='Runs a script.', when_to_use='When asked.',
                  runnable_via_skill_exec=True, tool_surfaces=[])
    return [extension, script]


def test_registered_tools_change_nothing_and_a_script_keeps_its_own_door(monkeypatch, tmp_path):
    bare = _section(monkeypatch, tmp_path, _rows([]))
    registered = _section(monkeypatch, tmp_path, _rows(['screenshot', 'click', 'type_text']))
    assert (registered.full_text, registered.operative_view) == (bare.full_text, bare.operative_view)
    for text in (registered.full_text, registered.operative_view):
        assert 'unix_computer_use' in text and 'script_tool' in text
        assert all(word not in text for word in ('registered tool', 'Connections', 'call_tool', 'enable_tools',
                                                  'ext_19_r_unix_computer_use_'))
    assert '  Tools: skill_exec' in registered.full_text
