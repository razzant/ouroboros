"""One call's configured secrets survive every conventional rule, in each copy of the call somebody reads or keeps.

Every value is invented and inert; the models and consumers are doubles.
"""
from __future__ import annotations

import base64
import json
import time

import pytest

from ouroboros import redaction, safety, safety_gates, secret_masking
from tests._safety_fixtures import supervisor as supervisor_fixture

supervisor = supervisor_fixture
TAIL = "/invented-tail-5e83"
# Each value is cut in the middle by one conventional rule: a token shape, a URL credential, a keyed literal.
CROSSED = {
    "token": ("ghp_" + "A" * 30 + TAIL, "fetch {} now"),
    "url": ("pw-9d1f@host" + TAIL, "https://reader:{} then-ordinary"),
    "keyed": ("p4ssw0rd-9d1f-invented tail-5e83", "password={} "),
}
BODY = base64.b64encode(bytes(range(48))).decode()


def _left(shown: str) -> bool:
    return any(part in shown for part in ("invented-tail", "tail-5e83", "9d1f", "A" * 30))


@pytest.fixture
def configured(monkeypatch):
    def configure(*values):
        for module in (redaction, safety):
            monkeypatch.setattr(module, "configured_secret_values", lambda *a, **k: values)
    return configure


@pytest.mark.parametrize("shape", sorted(CROSSED))
@pytest.mark.parametrize("tool,field", [("run_command", "cmd"), ("ext_mail_send", "body")])
def test_no_rule_leaves_part_of_a_configured_value_in_a_call(configured, shape, tool, field):
    from ouroboros.utils import sanitize_tool_args_for_log

    value, frame = CROSSED[shape]
    configured(value)
    text = "ORDINARY_HEAD " + frame.format(value) + "ORDINARY_END"
    args = {field: ["sh", "-c", text] if field == "cmd" else text, "note": "ordinary words stay"}
    for shown in (safety._render_subject_json(args, tool_name=tool),
                  safety._render_subject_json(args, tool_name=tool, compact=True),
                  safety._exact_call(tool, args), json.dumps(sanitize_tool_args_for_log(tool, args)),
                  json.dumps(redaction.redact_call_projection(args).value)):
        assert not _left(shown), shown
        assert "ORDINARY_HEAD" in shown and "ORDINARY_END" in shown, shown


def test_the_check_its_compact_form_and_its_repair_carry_no_part_of_it(supervisor, configured, monkeypatch):
    h, (value, frame) = supervisor, CROSSED["token"]
    configured(value)
    args = {"cmd": ["sh", "deploy.sh", frame.format(value)]}
    h.replies.extend(["not an answer", {"status": "SAFE", "reason": "fine"}])
    assert safety.check_safety("run_command", args, ctx=h.ctx)[0]
    assert len(h.calls) == 2, "the unparsed first answer is repaired once"
    size = len(safety._build_check_prompt("run_command", args, ctx=h.ctx).encode("utf-8"))
    monkeypatch.setattr(safety, "_SAFETY_BUNDLE_BYTE_BUDGET", size - 1)
    assert safety.check_safety("run_command", {**args, "cwd": "."}, ctx=h.ctx)[0]
    assert len(h.calls) == 3
    for call in h.calls:
        assert not _left(json.dumps(call, default=str))
        assert "deploy.sh" in json.dumps(call, default=str)


def test_the_retained_dispatch_source_masks_the_arguments_and_keeps_the_identities(configured, tmp_path):
    from ouroboros.observability import persist_call, read_call_payload
    from ouroboros.tool_call_log import persist_dispatch_source

    value, frame = CROSSED["token"]
    configured(value, "garden")
    invocation = {"invocation_id": "garden-0042"}
    persist_dispatch_source({}, tmp_path / "logs", "t1", invocation, "run_command",
                            {"cmd": [frame.format(value)], "env": {value: "1", "PLAIN": "kept"}})
    assert invocation["args_source_status"] == "ready", "an identity that holds a configured word still reads back"
    _, payload, _ = read_call_payload(tmp_path, task_id="t1", call_id="tool_dispatch_garden-0042")
    assert not _left(json.dumps(payload)) and payload["arguments"]["env"] == {"***": "1", "PLAIN": "kept"}
    assert payload["arguments"]["cmd"] == ["fetch *** now"]
    persist_call(tmp_path, task_id="t1", call_id="c2", call_type="tool_call", keep_raw=False,
                 payload={"args": {"x": "the garden"}, "result": "the garden is open"})
    _, payload, _ = read_call_payload(tmp_path, task_id="t1", call_id="c2")
    assert payload == {"args": {"x": "the ***"}, "result": "the garden is open"}, "a result keeps its ordinary words"


def test_keys_masked_alike_stay_apart_and_each_rule_is_recorded(configured):
    configured("invented-a1b2c3", "invented-d4e5f6")
    found = redaction.redact_call_projection({"invented-a1b2c3": "one", "invented-d4e5f6": "invented-a1b2c3"})
    assert found.value == {"***": "one", "***#2": "***"}
    assert [record.rule for record in found.records] == ["configured_value"]
    assert "invented" not in json.dumps(found.manifest())
    assert redaction.redact_call_projection("plain words").records == []


def test_a_value_keeps_its_field_protection_and_the_record_its_fields_when_their_names_are_settings(configured, tmp_path):
    from ouroboros.observability import read_call_payload
    from ouroboros.tool_call_log import persist_dispatch_source

    configured("password", "arguments")
    other = "invented-other-entry-7c4e"
    found = redaction.redact_call_projection({"password": other, "note": "ordinary"})
    assert other not in json.dumps(found.value) and "password" not in json.dumps([found.value, found.manifest()])
    invocation = {"invocation_id": "garden-0043"}
    persist_dispatch_source({}, tmp_path / "logs", "t1", invocation, "run_command", {"password": other, "cmd": ["ls"]})
    assert invocation["args_source_status"] == "ready"
    _, payload, _ = read_call_payload(tmp_path, task_id="t1", call_id="tool_dispatch_garden-0043")
    assert payload["arguments"]["cmd"] == ["ls"] and other not in json.dumps(payload)


def test_the_tools_own_fields_are_masked_in_each_kept_and_previewed_copy(configured, tmp_path):
    from ouroboros.config import SETTINGS_DEFAULTS
    from ouroboros.observability import read_call_payload
    from ouroboros.tool_call_log import persist_dispatch_source
    from ouroboros.utils import sanitize_tool_args_for_log

    configured()
    typed, pasted, product = "invented-form-entry-3a9b", "invented-pasted-entry-6d2f", sorted(SETTINGS_DEFAULTS)[0]
    calls = {"browser_action": {"action": "fill", "selector": "#field", "value": typed},
             "run_command": {"cmd": ["deploy"], "env_from_settings": {"API": pasted, "NAMED": product}}}
    for number, (tool, args) in enumerate(calls.items()):
        invocation = {"invocation_id": f"garden-{number}"}
        persist_dispatch_source({}, tmp_path / "logs", "t1", invocation, tool, args)
        kept = read_call_payload(tmp_path, task_id="t1", call_id=f"tool_dispatch_garden-{number}")[1]["arguments"]
        for shown in (kept, sanitize_tool_args_for_log(tool, args), redaction.redact_call_projection(args, tool=tool).value):
            assert typed not in json.dumps(shown) and pasted not in json.dumps(shown)
            assert tool != "run_command" or shown["env_from_settings"]["NAMED"] == product
    assert calls["browser_action"]["value"] == typed, "the call itself is unchanged"
    configured(product)  # a configured value that is also a built-in setting's name stays out of each copy
    persist_dispatch_source({}, tmp_path / "logs", "t1", {"invocation_id": "garden-named"}, "run_command", calls["run_command"])
    kept = read_call_payload(tmp_path, task_id="t1", call_id="tool_dispatch_garden-named")[1]["arguments"]
    for shown in (kept, sanitize_tool_args_for_log("run_command", calls["run_command"])):
        assert product not in json.dumps(shown) and shown["env_from_settings"]["NAMED"] == "***"


def test_unparsed_arguments_omit_only_text_that_may_hold_an_opaque_field(configured, tmp_path):
    from ouroboros.observability import persist_call, read_call_payload
    from ouroboros.tool_call_log import persist_dispatch_source

    configured()
    typed = "invented-form-entry-8e1c"
    cases = {"browser_action": ('{"action": "fill", "value": "' + typed, False),
             "run_command": ('{"cmd": ["ls", "-l"', True)}  # names no opaque field: ordinary arg-error evidence
    for number, (tool, (raw, kept_whole)) in enumerate(cases.items()):
        persist_dispatch_source({}, tmp_path / "logs", "t1", {"invocation_id": f"raw-{number}"}, tool, {"raw_arguments": raw})
        persist_call(tmp_path, task_id="t1", call_id=f"arg-error-{number}", call_type="tool_call", keep_raw=False,
                     payload={"tool": tool, "raw_arguments": raw, "result": "could not parse"})
        dispatch = read_call_payload(tmp_path, task_id="t1", call_id=f"tool_dispatch_raw-{number}")[1]
        error = read_call_payload(tmp_path, task_id="t1", call_id=f"arg-error-{number}")[1]
        for shown in (dispatch["arguments"]["raw_arguments"], error["raw_arguments"]):
            assert (shown == raw) if kept_whole else (typed not in shown and shown.startswith("[OMITTED: unparsed"))
        assert error["result"] == "could not parse" and dispatch["tool"] == tool


def test_the_owner_notice_masks_the_call_and_the_quoted_words(configured, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from ouroboros import safety_records

    value, frame = CROSSED["token"]
    configured(value)
    sent = []
    monkeypatch.setattr(safety_records, "_root_id", lambda ctx: "work")
    monkeypatch.setattr("ouroboros.tool_access_paths.canonical_data_root", lambda ctx: tmp_path)
    monkeypatch.setattr("supervisor.schedule_notes.owner_chat_id", lambda root: 1)
    monkeypatch.setattr("supervisor.terminal_delivery.enqueue_terminal_delivery_outcome",
                        lambda root, row, *a, **k: sent.append(row))
    text = frame.format(value)
    safety_records.tell_owner_over_flag(
        SimpleNamespace(), "run_command", {"cmd": [text + " " + "x" * 400]}, lambda: ("said", [], True, []),
        [{"owner": True, "reason": f"it would {text}", "quote": text}], "SUSPICIOUS")
    [row] = sent
    assert not _left(row["text"]) and "fetch *** now" in row["text"]


def test_the_owner_notice_masks_a_typed_value_by_its_tool_even_when_a_field_name_is_a_setting(configured, monkeypatch,
                                                                                              tmp_path):
    from types import SimpleNamespace

    from ouroboros import safety_records

    typed = "garden-typed-7c41"
    configured("action")  # the first pass shows the key that makes this a fill as ***
    sent = []
    monkeypatch.setattr(safety_records, "_root_id", lambda ctx: "work")
    monkeypatch.setattr("ouroboros.tool_access_paths.canonical_data_root", lambda ctx: tmp_path)
    monkeypatch.setattr("supervisor.schedule_notes.owner_chat_id", lambda root: 1)
    monkeypatch.setattr("supervisor.terminal_delivery.enqueue_terminal_delivery_outcome",
                        lambda root, row, *a, **k: sent.append(row))
    safety_records.tell_owner_over_flag(
        SimpleNamespace(), "browser_action", {"action": "fill", "selector": "#garden", "value": typed},
        lambda: ("said", [], True, []), [{"owner": True, "reason": "unusual", "quote": ""}], "SUSPICIOUS")
    [row] = sent
    assert typed not in row["text"] and f"[MASKED_FORM_VALUE: {len(typed)} chars]" in row["text"]


@pytest.mark.parametrize("headers", ["", "Proc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,0011AABB\n\n",
                                     "Comment: an invented garden key\n\n"])
@pytest.mark.parametrize("cut", [False, True])
def test_header_bearing_armor_is_masked_whole_or_cut(headers, cut):
    from ouroboros.tools.process_facts import masked_process_text

    armor = f"-----BEGIN RSA PRIVATE KEY-----\n{headers}{BODY}\n{BODY}\n"
    text = "ORDINARY_HEAD\n" + (armor + BODY[:20] if cut else armor + "-----END RSA PRIVATE KEY-----\nORDINARY_END\n")
    shown = masked_process_text(text)
    assert BODY[:20] not in shown and "[REDACTED_PRIVATE_KEY]" in shown, shown
    assert shown.startswith("ORDINARY_HEAD\n-----BEGIN RSA PRIVATE KEY-----\n") and (cut or "ORDINARY_END" in shown)
    assert "garden key" not in headers or "Comment: an invented garden key" in shown


def test_a_cut_key_before_a_complete_one_is_masked_too():
    complete = f"-----BEGIN PRIVATE KEY-----\n{BODY}\n-----END PRIVATE KEY-----\n"
    text = f"first\n-----BEGIN PRIVATE KEY-----\n{BODY}\n[cut]\nsecond\n{complete}"
    assert BODY[:16] not in secret_masking.redact_pem_private_keys(text, unterminated=True)
    for wrapped in ("\n".join(BODY[i:i + 8] for i in range(0, 40, 8)), "\\n".join(BODY[i:i + 8] for i in range(0, 36, 8)),
                    BODY[:10]):  # short wrapped lines, raw or escaped; a text that ends inside its first body line
        shown = secret_masking.redact_pem_private_keys(f"head\n-----BEGIN PRIVATE KEY-----\n{wrapped}", unterminated=True)
        assert all(BODY[i:i + 8] not in shown for i in range(0, 32, 8)) and shown.startswith("head\n"), shown
    joined = secret_masking.redact_pem_private_keys(f"head\n-----BEGIN PRIVATE KEY----- {BODY[:40]}\ntail\n",
                                                     unterminated=True)  # a long run joined to its BEGIN line
    assert BODY[:16] not in joined and joined.startswith("head\n"), joined
    for ordinary in ("-----BEGIN PRIVATE KEY----- missing", "grep '-----BEGIN PRIVATE KEY-----' notes.txt\nnothing found\n",
                     "-----BEGIN RSA PRIVATE KEY-----\nREADME\nLICENSE\nMakefile\nsetup.py\n",
                     "-----BEGIN PRIVATE KEY-----\n/srv/invented/gardenfixtures/notes.txt\n",  # a long run, then a suffix
                     "-----BEGIN PRIVATE KEY----- /srv/invented/gardenfixtures/notes.txt\n",  # the same on its line
                     "-----BEGIN PRIVATE KEY-----\n0\n",  # a short final count and its newline
                     "Look for -----BEGIN OPENSSH PRIVATE KEY-----\nat the top of the file, then\nchmod 600 it\n"):
        assert secret_masking.redact_pem_private_keys(ordinary, unterminated=True) == ordinary


def test_the_log_preview_is_masked_before_it_is_cut():
    from ouroboros.utils import sanitize_tool_result_for_log, truncate_for_log

    text = "head\n" + f"-----BEGIN PRIVATE KEY-----\n{(BODY + chr(10)) * 40}-----END PRIVATE KEY-----\n" + "tail"
    shown = truncate_for_log(sanitize_tool_result_for_log(text), 500)
    assert BODY[:16] not in shown and shown.startswith("head\n") and shown.endswith("tail")


def test_all_parts_of_a_display_address_use_one_settings_read(monkeypatch):
    reads = []

    def settings():
        reads.append(None)
        return ("fictional-garden",)

    monkeypatch.setattr(redaction, "configured_secret_values", settings)
    origin, path = redaction.shown_page_address("https://", "example.invalid", "/fictional-garden")
    assert origin == "https://example.invalid" and "fictional-garden" not in path
    assert len(reads) == 1


def test_the_walks_stay_linear_on_long_ordinary_input(configured):
    value = "ghp_" + "A" * 30 + TAIL
    begins = "-----BEGIN PRIVATE KEY-----\nComment: x\n" * 4000
    started = time.monotonic()
    secret_masking.redact_pem_private_keys(begins, unterminated=True)
    safety_gates.redact_process_text("name=value " * 20000 + value, configured_secrets=(value,))
    assert time.monotonic() - started < 20, "a quadratic scan of these inputs takes minutes"


def test_a_fill_receipt_names_the_field_and_size_and_the_page_gets_the_typed_text(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from ouroboros.tools import browser

    typed, filled = "invented-form-entry-4f0d", []

    async def fill(selector, value, timeout=None):
        filled.append((selector, value))

    async def unblocked(*args):
        return ""

    monkeypatch.setattr(browser, "_navigation_block_reason", unblocked)
    page = SimpleNamespace(set_default_timeout=lambda timeout: None, fill=fill)
    kind, receipt = asyncio.run(browser._act(SimpleNamespace(), page, None, "fill", "fill", "#garden", typed, "",
                                             1000, "", 1000, False))
    assert (kind, receipt) == ("receipt", f"Filled #garden ({len(typed)} chars)")
    assert filled == [("#garden", typed)], "the page receives the typed text unchanged"


def test_a_gateway_envelope_masks_its_targets_fields_and_names_any_other_payload_by_kind(configured, tmp_path):
    from ouroboros.observability import persist_call, read_call_payload
    from ouroboros.tool_call_log import persist_dispatch_source
    from ouroboros.utils import sanitize_tool_args_for_log

    configured()
    typed, pasted = "invented-form-entry-5b7e", "invented-pasted-entry-2c8a"
    envelopes = {
        "fill": {"name": "browser_action", "arguments": {"action": "fill", "selector": "#garden", "value": typed}},
        "env": {"name": "run_command", "arguments": {"cmd": ["deploy"], "env_from_settings": {"API": pasted}}},
        "text": {"name": "browser_action", "arguments": '{"action": "fill", "value": "' + typed},
        "list": {"name": "browser_action", "arguments": [typed]},
        "beside": {"name": "browser_action", "arguments": {"action": "click", "selector": "#ok"}, "extra": typed},
    }
    for gateway in ("call_tool", "call_mcp_tool"):
        for case, args in envelopes.items():
            invocation = {"invocation_id": f"{gateway}-{case}"}
            persist_dispatch_source({}, tmp_path / "logs", "t1", invocation, gateway, args)
            kept = read_call_payload(tmp_path, task_id="t1", call_id=f"tool_dispatch_{gateway}-{case}")[1]["arguments"]
            record = redaction.redact_call_record({"tool": gateway, "args": args, "result": "refused"}).value
            assert record["result"] == "refused" and record["tool"] == gateway
            for shown in (kept, sanitize_tool_args_for_log(gateway, args), record["args"]):
                assert typed not in json.dumps(shown) and pasted not in json.dumps(shown), (gateway, case, shown)
                assert shown["name"] == args["name"], "the target's name stays readable"
            assert case != "fill" or kept["arguments"] == {
                "action": "fill", "selector": "#garden", "value": f"[MASKED_FORM_VALUE: {len(typed)} chars]"}
            assert case != "env" or kept["arguments"]["cmd"] == ["deploy"]
            assert case != "text" or kept["arguments"] == f"[OMITTED: {gateway} payload, str, {len(args['arguments'])} chars]"
            assert case != "list" or kept["arguments"] == f"[OMITTED: {gateway} payload, list, 1 items]"
            assert case != "beside" or (kept["extra"] == f"[OMITTED: {gateway} payload, str, {len(typed)} chars]"
                                        and kept["arguments"] == {"action": "click", "selector": "#ok"})
        raw = '{"name": "browser_action", "arguments": {"selector": "#garden", "text": "' + typed
        persist_call(tmp_path, task_id="t1", call_id=f"raw-{gateway}", call_type="tool_call", keep_raw=False,
                     payload={"tool": gateway, "raw_arguments": raw, "result": "could not parse"})
        error = read_call_payload(tmp_path, task_id="t1", call_id=f"raw-{gateway}")[1]
        assert error["raw_arguments"] == f"[OMITTED: unparsed {gateway} arguments, {len(raw)} chars]"
        assert error["result"] == "could not parse"
    assert envelopes["fill"]["arguments"]["value"] == typed, "the call itself is unchanged"


def test_a_gateway_envelope_that_is_no_object_or_names_no_target_keeps_only_kinds_and_sizes(configured, tmp_path):
    from ouroboros.observability import read_call_payload
    from ouroboros.tool_call_log import persist_dispatch_source

    configured()
    typed = "invented-form-entry-9d41"
    for gateway in ("call_tool", "call_mcp_tool"):
        malformed = {
            "list": ([{"name": "browser_action", "arguments": {"action": "fill", "value": typed}}],
                     f"[OMITTED: {gateway} payload, list, 1 items]"),
            "text": (typed, f"[OMITTED: {gateway} payload, str, {len(typed)} chars]"),
            "number": (7, f"[OMITTED: {gateway} payload, int]"),
        }
        for case, (args, marker) in malformed.items():
            invocation = {"invocation_id": f"{gateway}-whole-{case}"}
            persist_dispatch_source({}, tmp_path / "logs", "t1", invocation, gateway, args)
            assert invocation["args_source_status"] == "ready", invocation
            kept = read_call_payload(tmp_path, task_id="t1", call_id=f"tool_dispatch_{gateway}-whole-{case}")[1]
            record = redaction.redact_call_record({"tool": gateway, "args": args, "result": "refused"}).value
            assert kept["arguments"] == record["args"] == marker and record["result"] == "refused", (gateway, case)
            assert redaction.redact_call_projection(args, tool=gateway).value == marker
        # A target no text names (absent, blank, an object) gives its arguments no field rules: kind and size only.
        target_args = {"action": "fill", "value": typed}
        for case, envelope in (("absent", {"arguments": target_args}), ("blank", {"name": "  ", "arguments": target_args}),
                               ("object", {"name": {"value": typed}, "arguments": target_args})):
            shown = redaction.redact_call_record({"tool": gateway, "args": envelope}).value["args"]
            assert typed not in json.dumps(shown), (gateway, case, shown)
            assert shown["arguments"] == f"[OMITTED: {gateway} payload, dict, 2 items]", (gateway, case, shown)
            assert case != "blank" or shown["name"] == "  "
            assert case != "object" or shown["name"] == f"[OMITTED: {gateway} payload, dict, 1 items]"
    assert target_args["value"] == typed, "the call itself is unchanged"


def test_a_cut_key_masks_its_armor_lines_and_leaves_the_ordinary_lines_readable():
    def shown(text):
        return secret_masking.redact_pem_private_keys(text, unterminated=True)

    begin, end, mask = "-----BEGIN PRIVATE KEY-----", "-----END PRIVATE KEY-----", "[REDACTED_PRIVATE_KEY]"
    assert shown(f"head\n{begin}\n{BODY}\n{BODY[:20]}\n[cut]\ntail line\n") == f"head\n{begin}\n{mask}\n[cut]\ntail line\n"
    # A cut marker inside the block, then more of the key and its own END line: both runs are masked, the marker stays.
    resumed = f"{begin}\n{BODY}\n[cut]\n{BODY}\n{BODY[:12]}\n{end}\nafter\n"
    assert shown(resumed) == f"{begin}\n{mask}\n[cut]\n{mask}\n{end}\nafter\n"
    # After a line no key has, every later line that could be the key's is masked with it, whatever its width: a word or
    # a digest alone on its line cannot be told from armor (the known indistinguishability); the other lines stay.
    digest = "ab" * (len(BODY) // 2)
    text = f"{begin}\n{BODY}\n[cut]\nsha: listed\nabc123\n{digest}\ntail\n"
    assert shown(text) == f"{begin}\n{mask}\n[cut]\nsha: listed\n{mask}\n"
    for text, kept in (
        (f"{begin}\n{BODY}\n[cut]\n{BODY[:12]}\nnote: resumed\n", f"{begin}\n{mask}\n[cut]\n{mask}\nnote: resumed\n"),
        (f"{begin}\n{BODY[:40]}\n[cut]\n{BODY}\n", f"{begin}\n{mask}\n[cut]\n{mask}\n"),
        # A block its own END closes with a blank line inside: a key's body is masked, a placeholder's stays.
        (f"{begin}\n{BODY}\n\n{BODY}\n{end}\nafter\n", f"{begin}\n{mask}\n{end}\nafter\n"),
        (f"{begin}\nReplaceWithYourOwnKey\n\n{end}\n", None),
    ):
        assert shown(text) == (kept or text), text


def test_a_cut_keys_plus_is_armor_on_its_first_wrapped_and_later_lines():
    def shown(text):
        return secret_masking.redact_pem_private_keys(text, unterminated=True)

    begin, mask = "-----BEGIN PRIVATE KEY-----", "[REDACTED_PRIVATE_KEY]"
    # A line that begins with ``+`` keeps the key's width wherever it stands, so its short last line goes with it.
    for text in (f"{begin}\n+{BODY[1:]}\n{BODY}\n{BODY[:20]}\n[cut]\ntail line\n",
                 f"{begin}\n{BODY}\n+{BODY[1:]}\n{BODY}\n{BODY[:20]}\n[cut]\ntail line\n"):
        assert shown(text) == f"{begin}\n{mask}\n[cut]\ntail line\n", text
    assert shown(f"{begin}\n+{BODY[1:12]}\n{BODY[12:24]}\n{BODY[24:30]}\n[cut]\n") == f"{begin}\n{mask}\n[cut]\n"
    # A diff's added lines: each ``+`` counts alike; a ``+`` alone on its line (the blank after the headers) is a gap.
    headers = "+Proc-Type: 4,ENCRYPTED\n+DEK-Info: AES-128-CBC,00\n"
    diff = f"+{begin}\n{headers}+\n+{BODY}\n+{BODY[:20]}\n[cut]\n"
    assert shown(diff) == f"+{begin}\n{headers}{mask}\n[cut]\n"
    # Only that diff line's own ``+`` makes a line blank: in a plain block, and as a second ``+``, it is armor.
    assert shown(f"{begin}\n{BODY}\n+\n") == f"{begin}\n{mask}\n"
    assert shown(f"+{begin}\n+{BODY}\n+\n++\n") == f"+{begin}\n{mask}\n"
    # One pass per line: a long run of ``+`` before a character no armor has stays readable.
    started = time.monotonic()
    for text, kept in ((f"{begin}\n{BODY}\n" + "+" * 50_000 + "!\n", f"{begin}\n{mask}\n" + "+" * 50_000 + "!\n"),
                       (f"{begin}\n{BODY[:12]}\n" + "+" * 50_000 + "!", None),
                       (f"{begin}\n" + "+ " * 50_000 + "!", None)):
        assert shown(text) == (kept or text)
    assert time.monotonic() - started < 20, "a prefix that shares ``+`` with the armor rescans each line: minutes"


def test_each_stream_is_masked_on_its_own_so_neither_hides_nor_closes_the_other():
    from ouroboros.tools.process_facts import check_output_views, masked_process_text

    stdout = f"out line\n-----BEGIN PRIVATE KEY-----\n{BODY}\n{BODY[:20]}"
    stderr = "warning: ordinary stderr line\n-----END PRIVATE KEY-----\n"
    masked = masked_process_text((stdout, stderr))
    assert BODY[:16] not in masked and "[REDACTED_PRIVATE_KEY]" in masked, masked
    assert masked.startswith("out line\n") and "\nwarning: ordinary stderr line\n-----END PRIVATE KEY-----" in masked
    assert masked_process_text((stdout, "")) == masked_process_text(stdout), "no stderr adds no line"
    summary, view, _ = check_output_views(None, (stdout, stderr))
    for text in (summary, view):
        assert BODY[:16] not in text and "warning: ordinary stderr line" in text and "out line" in text


def test_a_copy_that_joins_both_streams_never_reads_one_streams_header_with_the_others_lines():
    from ouroboros.tools.process_facts import check_output_views, redact_process_data
    from ouroboros.tools.shell_process import _format_process_output

    begin, mask = "-----BEGIN PRIVATE KEY-----", "[REDACTED_PRIVATE_KEY]"
    # stdout ends on a BEGIN line with no key after it; stderr opens with a long word. The result, its egress, the
    # check's views and its receipt keep every line as written.
    stdout, stderr = f"listing\n{begin}\n", "InventedStderrWordLongerThanSixteen\nsecond\n"
    shell = _format_process_output(stdout, stderr)
    assert redact_process_data(shell) == shell == f"STDOUT:\n{stdout}\n\nSTDERR:\n{stderr}"
    summary, view, _ = check_output_views(None, (stdout, stderr))
    receipt = redact_process_data({"summary": summary, "status": "fail"})
    assert redact_process_data(view) == view == summary == receipt["summary"] == f"{stdout}\n{stderr}".strip()
    # A key its own stream cuts off is masked where that stream is written; the copies keep that mask as it is.
    cut = _format_process_output(f"{begin}\n{BODY}\n{BODY[:20]}", "warning: ordinary stderr line\n")
    assert cut == f"STDOUT:\n{begin}\n{mask}\n\nSTDERR:\nwarning: ordinary stderr line\n" == redact_process_data(cut)
