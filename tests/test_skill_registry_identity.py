"""A registry (ClawHub) release keeps one identity from staging to landing, with or without declared
dependencies, and every reader that hashes a payload agrees on the bucket's per-install notes."""
import hashlib
import io
import json
import zipfile

import pytest

from ouroboros.skill_identity import PER_INSTALL_NOTE_BUCKETS
from ouroboros.skill_install_record import read_install_record
from ouroboros.skill_loader import find_skill, load_skill
from ouroboros.skill_publish_snapshot import capture_skill_publish_candidate
from ouroboros.skill_review_packs import frozen_payload_files, payload_pack
from tests._cases import case_folders
from tests._clawhub_registry import ROW, Registry


def _registry(tmp_path, monkeypatch, dependencies, files=None, front_extra=None):
    from ouroboros.marketplace import install
    from ouroboros.marketplace.clawhub import ClawHubArchive, ClawHubSkillSummary
    drive = tmp_path / 'data'
    monkeypatch.setattr('ouroboros.config.SETTINGS_PATH', drive / 'settings.json')
    monkeypatch.delenv('OUROBOROS_SKILLS_REPO_PATH', raising=False)
    monkeypatch.setenv('OUROBOROS_REVIEW_ENFORCEMENT', 'blocking')
    row = {'id': 'clawhub', 'kind': 'registry', 'name': 'ClawHub', 'trust': 'review', 'confirmed': True}
    monkeypatch.setenv('OUROBOROS_SKILL_SOURCES', json.dumps([row]))
    latest = {'version': '1.0.0'}
    monkeypatch.setattr(install, '_registry_info', lambda slug, *, registry_url=None: ClawHubSkillSummary(
        slug=slug, latest_version=latest['version']))

    def download(slug, *, version=None, registry_url=None):
        version = version or latest['version']
        front = {'name': 'demo', 'description': 'Real adapted registry payload', 'version': version}
        if dependencies:
            front['metadata'] = {'openclaw': {'install': [{'kind': 'pip', 'package': 'requests'}]}}
        if front_extra:
            front['metadata'] = {'openclaw': front_extra}
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as archive:
            archive.writestr('SKILL.md', '---\n' + json.dumps(front) + '\n---\nDemo.\n')
            for rel, body in (files or {}).items():
                archive.writestr(rel, body)
        content = buffer.getvalue()
        return ClawHubArchive(slug=slug, version=version, content=content,
                              sha256=hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(install, '_registry_download', download)
    return drive, install, latest


@pytest.mark.parametrize('dependencies', [False, True], ids=['no-dependencies', 'declared-dependencies'])
def test_real_registry_install_record_matches_landed_payload(tmp_path, monkeypatch, dependencies):
    drive, storage, _ = _registry(tmp_path, monkeypatch, dependencies)
    result = storage.install_skill(drive, tmp_path, slug='demo', auto_review=False,
        install_record={'source': {'id': 'clawhub', 'kind': 'registry'}, 'basis': 'trusted'})
    assert result.ok, result.error
    loaded = find_skill(drive, 'demo')
    assert not loaded.load_error
    record = read_install_record(drive, 'demo')
    assert record['release']['digest'] == loaded.content_hash
    assert loaded.review.gate_for(loaded.content_hash)['executable_review']


def test_a_registry_install_leaves_the_decision_about_a_key_to_the_owner(tmp_path, monkeypatch):
    """Landing the files decides no grant: the key a ClawHub skill asks for is still open, so the accepted skill runs
    without it and its card asks, as for a skill of any other source."""
    from ouroboros.skill_loader import grant_status_for_skill

    drive, storage, _ = _registry(tmp_path, monkeypatch, False, files={'scripts/run.py': 'print(1)\n'},
                                  front_extra={'requires': {'env': ['WEATHER_TOKEN'], 'bins': ['python3']}})
    monkeypatch.setattr('ouroboros.config.DATA_DIR', drive)
    monkeypatch.setenv('OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS', 'false')
    drive.mkdir(exist_ok=True)
    (drive / 'settings.json').write_text(json.dumps({'WEATHER_TOKEN': 'synthetic'}), encoding='utf-8')
    landed = storage.install_skill(drive, tmp_path, slug='demo', auto_review=False,
        install_record={'source': {'id': 'clawhub', 'kind': 'registry'}, 'basis': 'trusted'})
    assert landed.ok, landed.error
    status = grant_status_for_skill(drive, find_skill(drive, 'demo'))
    assert (status['granted_keys'], status['pending_keys']) == ([], ['WEATHER_TOKEN'])
    assert status['usable'] is True and status['content_hash'] == ''


@pytest.mark.parametrize('dependencies', [False, True], ids=['no-dependencies', 'declared-dependencies'])
def test_registry_rejection_records_the_digest_actually_reviewed(tmp_path, monkeypatch, dependencies):
    from ouroboros import skill_source_install as installer
    from ouroboros.skill_loader import SkillReviewState, save_review_state
    drive, storage, latest = _registry(tmp_path, monkeypatch, dependencies)
    assert storage.install_skill(drive, tmp_path, slug='demo', auto_review=False).ok
    latest['version'] = '2.0.0'
    assert installer.update_installed(drive, 'demo', mode='replace')['needs_review']
    digest = find_skill(drive, 'demo').content_hash
    save_review_state(drive, 'demo', SkillReviewState(status='blockers', content_hash=digest))
    assert installer.settle_pending_update(drive, 'demo')['status'] == 'restored'
    assert read_install_record(drive, 'demo')['update_rejected']['digest'] == digest


@pytest.fixture
def shared_name(tmp_path, monkeypatch):
    drive = tmp_path / 'data'
    drive.mkdir()
    monkeypatch.setattr('ouroboros.config.SETTINGS_PATH', drive / 'settings.json')
    monkeypatch.delenv('OUROBOROS_SKILLS_REPO_PATH', raising=False)
    monkeypatch.setenv('OUROBOROS_SKILL_SOURCES', json.dumps([ROW]))
    return drive, Registry('steipete/weather', 'lfengwa2/weather', 'hillstreet-ph/oc-weather').attach(monkeypatch)


def test_two_authors_of_one_name_install_beside_each_other_and_update_from_their_own_author(shared_name):
    from ouroboros import skill_source_install as installer

    drive, registry = shared_name
    with pytest.raises(installer.SkillInstallError, match='on ClawHub: clawhub/steipete/weather, clawhub/lfengwa2/weather. Name one') as asked:
        installer.install_item(drive, 'clawhub/weather')
    assert (asked.value.code, asked.value.status) == ('author_needed', 409)

    ids = ('clawhub/steipete/weather', 'clawhub/lfengwa2/weather', 'clawhub/oc-weather')
    names = [installer.install_item(drive, each)['name'] for each in ids]
    assert names == ['weather', 'weather-lfengwa2', 'oc-weather']
    assert [read_install_record(drive, name)['entry'] for name in names] == [
        'steipete/weather', 'lfengwa2/weather', 'hillstreet-ph/oc-weather'], 'the author is kept, also one never asked for'

    registry.versions = dict.fromkeys(registry.versions, '2.0.0')
    registry.asked.clear()
    assert installer.update_installed(drive, 'weather-lfengwa2', mode='replace')['name'] == 'weather-lfengwa2'
    assert {author for _what, author in registry.asked} == {'lfengwa2'}
    assert 'weather of lfengwa2, 2.0.0.' in (find_skill(drive, 'weather-lfengwa2').skill_dir / 'SKILL.md').read_text(encoding='utf-8')
    registry.versions = dict.fromkeys(registry.versions, '3.0.0')
    installer.update_installed(drive, 'weather', mode='replace', version='2.0.0')
    assert 'weather of steipete, 2.0.0.' in (find_skill(drive, 'weather').skill_dir / 'SKILL.md').read_text(
        encoding='utf-8'), 'the release the card showed, not the one that came out since'
    with pytest.raises(installer.SkillInstallError, match='updates from there') as refused:
        installer.update_installed(drive, 'weather-lfengwa2', mode='replace', author='steipete')
    assert refused.value.code == 'another_author'


def _left_by_the_previous_version(drive, name):
    """An installed copy as that version wrote it for ``clawhub/<name>``: its records hold a name and no author."""
    folder, state = drive / 'skills' / 'clawhub' / name, drive / 'state' / 'skills' / name
    folder.mkdir(parents=True)
    state.mkdir(parents=True)
    note = {'schema_version': 1, 'source': 'clawhub', 'slug': name, 'sanitized_name': name, 'version': '1.0.0',
            'sha256': '0e' * 32, 'installed_at': '2026-12-01T15:01:34+00:00', 'clawhub_slug': name}
    (folder / 'SKILL.md').write_text(
        f'---\nname: {name}\ndescription: d\nversion: 1.0.0\ntype: instruction\n---\nOld.\n', encoding='utf-8')
    (folder / '.clawhub.json').write_text(json.dumps(note), encoding='utf-8')
    (state / 'clawhub.json').write_text(json.dumps({**note, 'registry_url': 'https://clawhub.ai/api/v1'}), encoding='utf-8')
    (state / 'install.json').write_text(json.dumps({
        'source': {'id': 'clawhub', 'kind': 'registry', 'name': 'ClawHub'}, 'basis': 'trusted', 'official': False,
        'installed_by': 'owner', 'turn_on_when_ready': True, 'entry': name, 'base_digest': 'ac' * 32,
        'release': {'version': '1.0.0', 'digest': 'ac' * 32}, 'schema_version': 1,
        'installed_at': '2026-12-01T15:01:34+00:00'}), encoding='utf-8')


def test_a_rejected_first_update_keeps_whose_it_was(shared_name, monkeypatch):
    """Its review finds blockers and the old copy returns with a record that names no author; «Update without review»
    of that very release, which sends its digest alone, still knows whose it is."""
    from ouroboros import skill_source_install as installer
    from ouroboros.skill_install_record import install_listing_fields, settle_pending_update
    from ouroboros.skill_loader import SkillReviewState, save_review_state

    drive, _registry_of_two = shared_name
    monkeypatch.setenv('OUROBOROS_SKILL_SOURCES', json.dumps([{**ROW, 'trust': 'review'}]))
    _left_by_the_previous_version(drive, 'weather')
    landed = installer.update_installed(drive, 'weather', mode='replace', author='steipete')
    save_review_state(drive, 'weather', SkillReviewState(status='blockers', content_hash=find_skill(drive, 'weather').content_hash,
        findings=[{'item': 'bug_hunting', 'verdict': 'FAIL', 'severity': 'critical', 'reason': 'r'}], reviewer_models=['m'],
        timestamp='2026-12-24T00:00:00+00:00'))
    assert settle_pending_update(drive, 'weather', expected_update=landed['pending_update'])['status'] == 'restored'
    record = read_install_record(drive, 'weather')
    assert (record['entry'], install_listing_fields(record)['update_rejected']['author']) == ('weather', 'steipete')  # the page names whose it is
    assert installer.update_installed(drive, 'weather', mode='replace', digest=record['update_rejected']['digest'], skip_review=True)['ok']
    assert read_install_record(drive, 'weather')['entry'] == 'steipete/weather'


def test_a_copy_installed_before_authors_were_recorded_learns_its_author_once(shared_name, monkeypatch):
    from ouroboros import skill_source_install as installer
    from ouroboros.skill_source_catalog import item_detail

    drive, registry = shared_name
    for name in ('weather', 'oc-weather'):
        _left_by_the_previous_version(drive, name)

    def text(name):
        return (drive / 'skills' / 'clawhub' / name / 'SKILL.md').read_text(encoding='utf-8')

    for author in ('steipete', 'lfengwa2'):
        shown = item_detail(drive, f'clawhub/{author}/weather')['item']['installed']
        assert (shown['state'], shown['author_unknown']) == ('installed', True)
    with pytest.raises(installer.SkillInstallError, match='on ClawHub: clawhub/steipete/weather, clawhub/lfengwa2/weather. Name one') as asked:
        installer.update_installed(drive, 'weather', mode='replace')
    assert asked.value.code == 'author_needed'
    # Nobody has to guess whose the old copy is to have another author's beside it; its own name alone is still the copy.
    assert installer.install_item(drive, 'clawhub/lfengwa2/weather')['name'] == 'weather-lfengwa2'
    for only_one in ('clawhub/oc-weather', 'clawhub/hillstreet-ph/oc-weather'):  # nobody else publishes it: the copy is this one
        with pytest.raises(installer.SkillInstallError, match='already exists — update oc-weather'):
            installer.install_item(drive, only_one)
    assert not (drive / 'skills' / 'clawhub' / 'oc-weather-hillstreet-ph').exists()
    with pytest.raises(installer.SkillInstallError, match='install steipete/notes beside it'):
        installer.update_installed(drive, 'weather', mode='replace', author='steipete/notes')
    assert 'Old.' in text('weather') and 'Old.' in text('oc-weather')

    # Whose it is, said by the author's name, by the whole name the refusal quotes or by the catalog's id.
    assert installer.update_installed(drive, 'weather', mode='replace', author='clawhub/steipete/weather')['name'] == 'weather'
    assert read_install_record(drive, 'weather')['entry'] == 'steipete/weather' and 'weather of steipete' in text('weather')
    registry.asked.clear()
    installer.update_installed(drive, 'weather', mode='replace')
    assert {author for _what, author in registry.asked} == {'steipete'}, 'the choice is remembered'
    # The id of its registry passed to another, trusted one: the files still come from the first, and so does the trust.
    monkeypatch.setenv('OUROBOROS_SKILL_SOURCES', json.dumps([
        {**ROW, 'url': 'https://registry.clawhub.ai/api/v1', 'trust': 'trusted'}, {**ROW, 'id': 'first', 'trust': 'review'}]))
    assert installer.update_installed(drive, 'weather', mode='replace')['basis'] == 'review'
    # Trusted for one release and then taken off the list, its registry gives the next release no trust.
    for rows, basis in (([{**ROW, 'trust': 'trusted'}], 'trusted'),
                        ([{**ROW, 'url': 'https://registry.clawhub.ai/api/v1', 'trust': 'review'}], 'review')):
        monkeypatch.setenv('OUROBOROS_SKILL_SOURCES', json.dumps(rows))
        assert installer.update_installed(drive, 'weather', mode='replace')['basis'] == basis
    monkeypatch.setenv('OUROBOROS_SKILL_SOURCES', json.dumps([ROW]))
    assert 'author_unknown' not in item_detail(drive, 'clawhub/steipete/weather')['item']['installed']


def test_another_registrys_skill_of_that_name_lands_beside(shared_name, monkeypatch):
    """Its card offers Install, so the installed copy must not be taken for it, whether that copy's author is on record
    or not."""
    from ouroboros import skill_source_install as installer

    drive, _registry_of_two = shared_name
    monkeypatch.setenv('OUROBOROS_SKILL_SOURCES', json.dumps(
        [ROW, {**ROW, 'id': 'corp', 'name': 'Corp', 'url': 'https://registry.clawhub.ai/api/v1'}]))
    _left_by_the_previous_version(drive, 'oc-weather')
    assert installer.install_item(drive, 'clawhub/steipete/weather')['name'] == 'weather'
    beside = [installer.install_item(drive, f'corp/{slug}')['name'] for slug in ('hillstreet-ph/oc-weather', 'steipete/weather')]
    assert beside == ['oc-weather-hillstreet-ph', 'weather-steipete']


def test_the_copy_an_update_replaced_can_be_put_back(shared_name):
    """The page sends the person to Ouroboros for it: he finds the kept files with his own tools, and those of a skill
    without packages pass, the host's notes left out, as the replacement he reviews and switches to."""
    import shutil

    from ouroboros import skill_source_install as installer
    from ouroboros.skill_candidate import prepare_candidate
    from ouroboros.tool_access import resource_root_path
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    drive, _registry_of_two = shared_name
    _left_by_the_previous_version(drive, 'weather')
    installer.update_installed(drive, 'weather', mode='replace', author='lfengwa2')
    tools = ToolRegistry(repo_dir=drive.parent, drive_root=drive)
    tools._ctx = ctx = ToolContext(repo_dir=drive.parent, drive_root=drive, task_id='put-back')
    kept = 'skills/clawhub/.rollback/weather.previous'
    assert 'SKILL.md' in tools.execute('list_files', {'root': 'runtime_data', 'path': kept})
    assert 'Old.' in tools.execute('read_file', {'root': 'runtime_data', 'path': f'{kept}/SKILL.md'})
    shutil.copytree(drive / kept, resource_root_path(ctx, 'task_drive') / 'back',
                    ignore=shutil.ignore_patterns('.clawhub.json', 'SKILL.openclaw.md'))
    with prepare_candidate(ctx, 'weather', {'root': 'task_drive', 'path': 'back'}) as replacement:
        assert 'Old.' in (replacement.skill.skill_dir / 'SKILL.md').read_text(encoding='utf-8')


def test_registry_install_and_update_keep_credential_like_payload_files(tmp_path, monkeypatch):
    """The archive owner refuses no credential-like name: a release's `.env`/`credentials.json`/`id_rsa`
    land with their exact bytes on install and on update, inside the release digest the record and the
    pending review bind."""
    from ouroboros import skill_source_install as installer
    files = {'.env': b'TOKEN=synthetic-first\n', 'config/prod.env': b'MODE=fixture\n',
             'credentials.json': b'{"fixture": true}\n', 'id_rsa': b'SYNTHETIC KEY FIXTURE\n'}
    drive, storage, latest = _registry(tmp_path, monkeypatch, False, files=files)
    assert storage.install_skill(drive, tmp_path, slug='demo', auto_review=False).ok
    installed = find_skill(drive, 'demo')
    assert not installed.load_error
    assert {rel: (installed.skill_dir / rel).read_bytes() for rel in files} == files
    assert read_install_record(drive, 'demo')['release']['digest'] == installed.content_hash
    files['.env'] = b'TOKEN=synthetic-second\n'
    latest['version'] = '2.0.0'
    assert installer.update_installed(drive, 'demo', mode='replace')['needs_review']
    updated = find_skill(drive, 'demo')
    assert not updated.load_error and updated.content_hash != installed.content_hash
    assert {rel: (updated.skill_dir / rel).read_bytes() for rel in files} == files


@pytest.mark.parametrize('dependencies', [False, True], ids=['no-dependencies', 'declared-dependencies'])
def test_registry_owner_skip_accepts_the_confirmed_real_payload(tmp_path, monkeypatch, dependencies):
    from ouroboros import skill_source_install as installer
    from ouroboros.skill_loader import SkillReviewState, save_review_state
    drive, storage, latest = _registry(tmp_path, monkeypatch, dependencies)
    # Dependency execution is outside this identity test; it must not install packages.
    monkeypatch.setattr('ouroboros.skill_dependencies.ensure_skill_dependencies',
                        lambda *a, **kw: ('installed', ''))
    assert storage.install_skill(drive, tmp_path, slug='demo', auto_review=False).ok
    latest['version'] = '2.0.0'
    assert installer.update_installed(drive, 'demo', mode='replace')['needs_review']
    digest = find_skill(drive, 'demo').content_hash
    save_review_state(drive, 'demo', SkillReviewState(status='blockers', content_hash=digest))
    assert installer.settle_pending_update(drive, 'demo')['status'] == 'restored'
    rejected = read_install_record(drive, 'demo')['update_rejected']
    result = installer.update_installed(drive, 'demo', mode='replace',
                                       digest=rejected['digest'], skip_review=True)
    assert result['acceptance']['accepted'], result


def test_loader_review_and_publication_agree_for_bucket_notes(subtests, tmp_path):
    case_paths = case_folders(tmp_path)
    for note, bucket in sorted(PER_INSTALL_NOTE_BUCKETS.items()):
        for own_bucket in [False, True]:
            tmp_path = next(case_paths)
            with subtests.test(note=note, bucket=bucket, own_bucket=own_bucket):
                directory = tmp_path / 'data' / 'skills' / (bucket if own_bucket else 'user') / 'demo'
                directory.mkdir(parents=True)
                (directory / 'SKILL.md').write_text('---\nname: demo\ndescription: Probe\ntype: instruction\n---\nDemo.\n', encoding='utf-8')
                (directory / note).write_text(json.dumps({'installed_at': 'synthetic',
                    'install_specs': {'raw': [{'kind': 'pip', 'package': 'requests'}]}}), encoding='utf-8')
                loaded = load_skill(directory, tmp_path / 'data')
                assert loaded and not loaded.load_error
                assert capture_skill_publish_candidate(loaded).content_hash == loaded.content_hash
                assert payload_pack(frozen_payload_files(directory, manifest_entry=loaded.manifest.entry,
                                                         manifest_scripts=loaded.manifest.scripts))
