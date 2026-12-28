"""``speaker_owner_account``: a connector that can cut a person off learns that this account is my human's elsewhere."""
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros import places
from ouroboros.consciousness_authority import consciousness_origin_metadata
from ouroboros.presence_context import focus_metadata, frame_focus_content
from ouroboros.safety import _build_check_prompt
from tests.test_presence_identity import focus, task_for  # noqa: F401 — the fixture of one ordinary place turn


def _confirm(root, *, provider="chat", connector="bridge", account="other-bot", person="person"):
    elsewhere = places.connect_place(root, connector=connector, provider=provider, account_id=account)
    places.edit_place(root, elsewhere.place_id, "confirm_owner_account", author="owner", platform_actor_id=person)


def _pair(root, text):
    folder = root / "state" / "skills" / "telegram"
    folder.mkdir(parents=True)
    (folder / "settings.json").write_text(text, encoding="utf-8")


def _turn(focus, provider="chat"):  # noqa: F811
    root, place, admission, event = focus
    return focus_metadata(admission, replace(event, provider=provider), "focus", 1, root)


def test_an_account_confirmed_for_another_bot_is_no_stranger_and_gains_nothing(focus):  # noqa: F811
    assert _turn(focus)["speaker_owner_account"] is False
    _confirm(focus[0])
    metadata = _turn(focus)
    assert metadata["speaker_owner_account"] is True
    assert metadata["focus"]["actor"]["owner_confirmed"] is False  # their words here are still not my human's


def test_other_people_and_other_providers_stay_strangers(focus):  # noqa: F811
    _confirm(focus[0], person="somebody-else")
    _confirm(focus[0], provider="other-chat")
    _pair(focus[0], json.dumps({"TELEGRAM_CHAT_ID": "person"}))  # this is no Telegram event
    assert _turn(focus)["speaker_owner_account"] is False


@pytest.mark.parametrize("saved,known", [
    (json.dumps({"TELEGRAM_CHAT_ID": " person "}), True), (json.dumps({"TELEGRAM_CHAT_ID": "-100500"}), False),
    (json.dumps({}), False), (None, False), ("{", None), ("[]", None),
])
def test_the_chat_paired_with_my_humans_own_bot_counts_on_telegram(focus, saved, known):  # noqa: F811
    if saved is not None:
        _pair(focus[0], saved)
    assert _turn(focus, "telegram")["speaker_owner_account"] is known


def test_what_cannot_be_read_is_unknown_and_never_a_stranger(focus, monkeypatch):  # noqa: F811
    def unreadable(*_args, **_kwargs):
        raise places.PlaceError("places_unreadable")

    monkeypatch.setattr(places, "place_rows", unreadable)
    assert _turn(focus)["speaker_owner_account"] is None
    root, _place, admission, event = focus
    assert focus_metadata(admission, event, "focus", 1)["speaker_owner_account"] is None  # no data root to read


def test_an_id_is_read_as_the_places_read_it(focus):  # noqa: F811
    root, place, admission, event = focus
    _confirm(root)
    padded = replace(event, actor={**event.actor, "platform_actor_id": " person "})
    assert focus_metadata(admission, padded, "focus", 1, root)["speaker_owner_account"] is True


def test_only_the_turn_itself_carries_it_and_nobody_reads_it_as_authority(focus):  # noqa: F811
    root = focus[0]
    shown = []
    for value in (True, False, None):
        metadata = {**_turn(focus), "speaker_owner_account": value}
        assert "speaker_owner_account" not in consciousness_origin_metadata(metadata, started_root=True)
        ctx = SimpleNamespace(task_metadata=metadata, drive_root=root, repo_dir=root)
        assert "speaker_owner_account" not in _build_check_prompt("read_file", {}, ctx=ctx)
        task = task_for(focus)
        task["metadata"].update(metadata)
        shown.append(frame_focus_content(task, "hello"))
    assert shown[0] == shown[1] == shown[2]
