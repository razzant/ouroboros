"""The server's command replies and boot-time notices carry a host notice whose template is the phrase
without its decorative mark (#5639); the row keeps the bytes it always wrote."""
import pytest

from ouroboros import host_notice, i18n_memory, server_process
from ouroboros.server_control import command_line
from ouroboros.server_maintenance import environment_review_notice
from ouroboros.server_process import FAULT_BUS_LOST, FAULT_LOOP_FAILED, fault_row_text, recovery_refused_row


def test_a_command_reply_keeps_its_mark_in_the_row_and_out_of_its_template():
    text, status, said = command_line("⚠️ ", "failed", "command_ignored_other_chat",
                                      "Command ignored: this transport is not the bound owner chat.")
    assert (text, status) == ("⚠️ Command ignored: this transport is not the bound owner chat.", "failed")
    assert said == {"notice": {"code": "command_ignored_other_chat", "template": text[len("⚠️ "):], "values": {}}}


def _dictionary(monkeypatch, entries):
    monkeypatch.setattr(i18n_memory, "cached_memory", lambda *_: {
        "entries": {i18n_memory.key_text(key): {"text": value} for key, value in entries.items()},
    })


def test_restart_names_the_landed_gate_without_offering_its_raw_evidence(monkeypatch):
    from ouroboros import review_overrides

    commits = "abc123 (review FAIL: critical findings; author continued: My {words})"
    gate = "Committed over a FAIL or no verdict: {commits}; deployment unconfirmed."
    monkeypatch.setattr(review_overrides, "landed_line_words", lambda *_a, **_k: (gate, {"commits": commits}))
    template = f"Restarting.\n{gate}"
    _dictionary(monkeypatch, {template: "Перезапуск.\nКоммиты: {commits}. Развёртывание не подтверждено."})
    text, fields = server_process.restart_notice(None, None)
    assert text == "♻️ " + template.format(commits=commits)
    assert fields["notice"] == {"code": "restarting", "template": template, "values": {"commits": commits}}
    assert host_notice.notice_line({"text": text, **fields}, "ru") == (
        f"Перезапуск.\nКоммиты: {commits}. Развёртывание не подтверждено.")


def test_the_environment_review_notice_has_one_text_for_the_log_and_a_template_for_the_chat(monkeypatch):
    keys = ("OUROBOROS_REVIEWER_SLOTS", "OUROBOROS_EFFORT_REVIEW")
    logged = environment_review_notice(keys)
    text, said = environment_review_notice(keys, said=True)
    assert text == logged and text.startswith("⚙️ Settings: ") and "Those values were" in text
    notice = said["notice"]
    assert notice["code"] == "environment_review_keys" and notice["values"] == {"keys": ", ".join(keys)}
    assert "⚙️" not in notice["template"] and "⚙️ " + notice["template"].format(**notice["values"]) == text
    one = environment_review_notice(keys[:1], said=True)[0]
    assert "is no longer read" in one and "That value was" in one


@pytest.mark.parametrize("cause, words", [
    (FAULT_BUS_LOST, "The event-bus process of this server exited; the server is restarting."),
    (FAULT_LOOP_FAILED, "The task loop failed three times in a row; the server is restarting."),
])
def test_the_generation_fault_and_recovery_rows_lose_only_their_mark(cause, words):
    assert fault_row_text(cause) == f"🛑 {words}"
    assert recovery_refused_row([]) == "♻️ Ouroboros did not start its recovery turn after the fault."
    assert recovery_refused_row(["a"]).endswith("; tasks with saved work wait for Resume.")


def test_a_translated_line_comes_from_the_template_so_the_mark_is_gone(monkeypatch):
    _dictionary(monkeypatch, {"Restarting.": "Перезапуск."})
    text, _, said = command_line("♻️ ", "", "restarting", "Restarting.")
    line, step = host_notice.line_parts({"text": text, **said}, "ru")
    assert (line, step) == ("Перезапуск.", "")


def test_upgrade_delivery_offers_only_constant_templates_and_keeps_its_once_only_row(tmp_path, monkeypatch):
    from ouroboros import upgrade_notices as upgrade
    from supervisor import message_bus, state

    settled = set(upgrade.BORN_SETTLED_NOTICE_KEYS + upgrade.JUDGED_BY_FACTS_NOTICE_KEYS) - {upgrade.LEGACY_MEMORY_NOTICE_KEY}
    st = {"owner_chat_id": 7, **dict.fromkeys(settled, "done")}
    labels = ["Old section {one}", "Old section {two}"]
    monkeypatch.setattr(state, "load_state", lambda: st)
    monkeypatch.setattr(state, "update_state", lambda update: update(st))
    monkeypatch.setattr(upgrade, "legacy_memory_facts", lambda _root: {"pieces": 4, "periods": 2, "labels": labels})
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    sent = []
    monkeypatch.setattr(message_bus, "send_with_budget", lambda *args, **kwargs: sent.append((args, kwargs)))
    upgrade.startup_upgrade_notices({})
    upgrade.startup_upgrade_notices({})
    ((chat_id, text), send), = sent
    assert chat_id == 7 and send["role"] == "system" and send["system_type"] == "legacy_memory_notice"
    assert text.startswith("🧠 Memory:") and "4 pieces over 2 periods (labelled Old section {one} … Old section {two})" in text
    assert send["require_write"] and send["ensure_record_boundary"]
    row = {"text": text, "role": "system", **send["progress_meta"]}
    template = row["notice"]["template"]
    assert not any(label in template for label in labels)
    assert not host_notice.is_coalescible_machine_notice(row, {"kind": "host"})
    offered = []
    _dictionary(monkeypatch, {})
    monkeypatch.setattr(host_notice, "_offer_misses", lambda missing, *_, host_template: offered.append((missing, host_template)))
    assert host_notice.notice_line(row, "ru", drive_root=tmp_path, record_misses=True) == text[len("🧠 "):]
    assert offered == [({i18n_memory.key_text(template): template}, True)]
    _dictionary(monkeypatch, {template: "Память: {n} частей, {periods} периода ({start} — {end})."})
    assert host_notice.notice_line(row, "ru", drive_root=tmp_path) == (
        "Память: 4 частей, 2 периода (Old section {one} — Old section {two}).")
