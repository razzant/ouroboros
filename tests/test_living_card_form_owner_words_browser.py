"""The ordinary user path of a living card's form: only what the owner typed is their words (#3769).

The owner keeps one proposed value, edits another, chooses a size and fills two separate empty text
fields. The host records the whole order, including the edit; each independently entered text is quotable
within its own field, never across the boundary between them.

This drives the real bundle in one browser engine against a real server with a temporary data root and
no external model. The card's author is not live, so the accepted press becomes a reply in the card's
chat. Read that row through Reply, recall and the owner corpus, including a merge and a fresh carried
read. The relay panel is a display of the ordinary projection of that same row in the original page;
no relay is sent and no destination room is opened.
"""
from __future__ import annotations

import time

import pytest

from tests.test_effort_range_browser import _evidence_dir, _launch, _open_chat
from tests.test_ui_smoke_playwright import direct_server_with_data as direct_server_with_data

pytestmark = [pytest.mark.ui_browser]

ENGINE = "webkit"

PROPOSAL = "Молочный улун"  # the task's proposal, which the owner leaves as it is
CHOSEN = "Большой"  # the option the owner picks
REQUEST, PICKUP = "без льда", "у окна"  # the owner's own words, in separate text controls
ENTERED_FIELDS = ["note", "pickup"]
ENTERED_TEXT = "\n".join((REQUEST, PICKUP))
PREFILL, ADDITION = "Сироп", " отдельно"
ASKING_TASK = "task-tea"  # the asking task (not live: the press becomes the owner's reply)

FIELDS = [
    {"name": "brew", "label": "Чай", "type": "text", "default": PROPOSAL},
    {"name": "size", "label": "Размер", "type": "select", "default": "Средний",
     "options": [{"value": "Маленький", "label": "Маленький"},
                 {"value": "Средний", "label": "Средний"},
                 {"value": "Большой", "label": "Большой"}]},
    {"name": "extras", "label": "Добавки", "type": "text", "default": PREFILL},
    {"name": "note", "label": "Просьба", "type": "text"},
    {"name": "pickup", "label": "Где оставить", "type": "text"},
    {"name": "cups", "label": "Чашки", "type": "number", "min": 1, "step": 1},
]
FORM = {"type": "form", "title": "Чай на дом", "fields": FIELDS, "submit": {"id": "order"}}
VALUES = {"brew": PROPOSAL, "size": CHOSEN, "extras": PREFILL + ADDITION,
          "note": REQUEST, "pickup": PICKUP, "cups": "1"}


def _tabs(form):
    return [{"type": "tabs", "id": "tea-tabs", "tabs": [
        {"label": "Заказ", "components": [form]},
        {"label": "О чае", "components": [{"type": "markdown", "text": "Молочный улун"}]},
    ]}]


def _seed(data_dir) -> str:
    """One card in Main's history, with a form that proposes a value the owner may keep."""
    from ouroboros import dialogue_store
    from ouroboros.card_store import write_card

    card = write_card(data_dir, chat_id=1, task_id=ASKING_TASK, title="Чай", fallback_text="Заказать чай",
                      kind="components", body={"components": _tabs(FORM), "data": {}})
    dialogue_store.append(data_dir, "chat", {
        "ts": "2026-11-29T09:00:00+00:00", "direction": "out", "chat_id": 1, "user_id": 0, "task_id": "",
        "text": card["fallback_text"], "type": "card",
        "card": {"card_id": card["card_id"], "kind": card["kind"], "title": card["title"], "revision": 1}})
    return card["card_id"]


def _replace_card(data_dir, card_id):
    from ouroboros.card_store import write_card

    # The normal store writer changes the declaration. No synthetic socket notification: the next ordinary
    # Submit discovers the stale card, which the live feed must then update through its own client.
    fields = [{**field, "default": "с лимоном"} if field["name"] == "note"
              else {**field, "default": ""} if field["name"] == "extras" else field for field in FIELDS]
    replacement = write_card(data_dir, chat_id=1, task_id=ASKING_TASK, title="Чай к вечеру",
                             fallback_text="Заказать чай", kind="components", replace=card_id,
                             body={"components": _tabs({**FORM, "fields": fields}), "data": {}})
    assert replacement["revision"] == 2


def _recorded_press(data_dir, card_id, timeout_sec=30.0):
    """The press the host recorded for this card, once it has one."""
    from ouroboros.card_store import load_card

    deadline = time.monotonic() + timeout_sec
    while True:
        record = load_card(data_dir, card_id) or {}
        submissions = [row for row in (record.get("submissions") or []) if isinstance(row, dict)]
        if submissions:
            assert len(submissions) == 1, submissions
            return submissions[0]
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.25)


def _settled_delivery(data_dir, card_id, request_id, timeout_sec=30.0):
    """The delivery the host settled for this press: ``forwarded`` (the owner's own reply in the card's chat),
    ``delivered`` (the author's mailbox), or ``owed`` when it could not be placed."""
    from ouroboros.card_store import load_card

    deadline = time.monotonic() + timeout_sec
    while True:
        record = load_card(data_dir, card_id) or {}
        row = next((item for item in (record.get("submissions") or [])
                    if isinstance(item, dict) and item.get("request_id") == request_id), None)
        if row and row.get("delivered") != "owed":
            return row.get("delivered")
        if time.monotonic() >= deadline:
            return (row or {}).get("delivered")
        time.sleep(0.25)


def _accepted_form_row(data_dir, card_id):
    from supervisor.message_ingress import accepted_chat_message

    submission = _recorded_press(data_dir, card_id)
    assert submission is not None, "the press was not recorded"
    assert submission["values"] == VALUES and submission["form"] is True, submission
    assert submission["entered"] == ENTERED_FIELDS and submission["revision"] == 2, submission
    request_id = submission["request_id"]
    assert _settled_delivery(data_dir, card_id, request_id) == "forwarded", submission
    row = accepted_chat_message(data_dir, 1, f"card_input:{card_id}:{request_id}")
    assert row is not None, "the press was not delivered to the card's chat"
    press = row["card_press"]
    assert press["card_id"] == card_id and press["request_id"] == request_id, press
    assert {key: press["submission"][key] for key in ("entered", "values", "revision", "form")} == {
        key: submission[key] for key in ("entered", "values", "revision", "form")
    }
    return row


def _show_form_readback(page, card, data_dir, row, evidence):
    import json

    from playwright.sync_api import expect

    from ouroboros.owner_relay import owner_quote, relay_envelope

    quote = owner_quote(data_dir, row)
    envelope = relay_envelope("tea-readback", [quote], chat_id=1)
    # Mount only the production renderer in this page. No relay row, route or delivery is exercised.
    card.evaluate("""async (element, envelope) => {
        const { createRelayQuote } = await import('/static/modules/chat_reply_quote.js');
        element.append(createRelayQuote(envelope));
    }""", envelope)
    panel = card.locator('[data-mode="relay"][data-relay-id="tea-readback"]')
    expect(panel).to_have_attribute("data-address", quote["source"]["address"])
    expect(panel.locator(".chat-quote-author")).to_have_text("Form submitted by you · Your words")
    expect(panel.locator(".chat-quote-text")).to_have_text(ENTERED_TEXT)
    details = panel.locator("details")
    details.locator("summary").click()
    expect(details).to_have_js_property("open", True)
    entries = details.locator(".chat-relay-fields > div")
    expect(entries).to_have_count(len(VALUES))
    for name, value in VALUES.items():
        entry = entries.filter(has=page.get_by_text(name, exact=True))
        expected = [json.dumps(value, ensure_ascii=False)]
        if name in ENTERED_FIELDS:
            expected.append("Independently entered")
        expect(entry.locator("dd")).to_have_text(expected)
    panel.screenshot(path=str(evidence / "living-card-form-readback.png"), animations="disabled")
    return quote


def _assert_carried_reading(root, row, digest, excluded):
    from types import SimpleNamespace

    from ouroboros import owner_words as ow
    from ouroboros.answer_facts import word_spans
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.safety_evidence import CARRIED_WORDS, with_author

    original = ow.carried_owner_corpus(SimpleNamespace(drive_root=root), source=row)

    def read_corpus(corpus):
        # An in-memory consumer of the real projection, not an admitted task or an authored evidence row.
        reader = SimpleNamespace(drive_root=root, task_id="tea-reader", task_metadata={
            "objective_author": {"kind": "task"}, "owner_corpus": corpus,
        })
        _initialize_owner_directives(reader, [])
        [view] = [item for item in ow.directive_owner_rows(reader) if item["source"] != ow.REPLY_TARGET]
        assert view["row_sha256"] == digest and view["source"] == "owner_mailbox"
        payload = view["answer_input"]
        assert payload["submitted_values"] == VALUES and payload["entered_fields"] == ENTERED_FIELDS
        expected_address = f"card {row['card_press']['card_id']} of task {ASKING_TASK}"
        assert payload["reply_address"] == expected_address
        [shown] = [with_author(item, reader.task_metadata) for item in ow.safety_sources(reader)]
        assert shown["author"] == CARRIED_WORDS and not shown.get("cited_by_this_call")
        assert shown["content"] == ENTERED_TEXT and shown["reply_to"]["address"] == expected_address
        assert shown["reply_to"]["submitted_values"] == VALUES
        assert shown["reply_to"]["entered_fields"] == ENTERED_FIELDS
        assert view["text"] == ENTERED_TEXT and word_spans(view["text"], payload) == (REQUEST, PICKUP)
        assert all(ow.owner_words_contain(reader, words) for words in (REQUEST, PICKUP))
        for words in excluded:
            assert not ow.owner_words_contain(reader, words), words
            assert ow.cited_owner_basis(reader, words)[0] is None, words
        return reader

    source = read_corpus(original)
    for words in (REQUEST, PICKUP):
        # The reader returns a citation from this row; merge it with the same retained source, once per field.
        cited, error = ow.cited_owner_basis(source, words)
        assert not error and cited is not None and cited["cited"] == words, error
        [merged] = ow.merged_corpus(original, [cited])
        assert merged["cited"] == words and merged["row_sha256"] == cited["row_sha256"] == digest
        assert merged["client_message_id"] == row["client_message_id"]
        assert merged["reply_to"] == cited["reply_to"] == original[0]["reply_to"]
        read_corpus([merged])


def test_a_form_default_the_owner_keeps_is_data_and_only_their_typing_is_their_words(direct_server_with_data, tmp_path):  # noqa: F811
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import expect, sync_playwright

    server = direct_server_with_data
    url, data_dir = server["url"], server["data_dir"]
    card_id = _seed(data_dir)
    evidence = _evidence_dir(tmp_path)

    with sync_playwright() as pw:
        browser, page = _launch(pw, ENGINE, viewport={"width": 1280, "height": 900})
        try:
            _open_chat(page, url, width=1280, height=900, theme="light")
            card = page.locator(f'.chat-card[data-card-id="{card_id}"]')
            form = card.locator("form[data-widget-form]")
            form.wait_for(state="visible", timeout=30_000)

            proposal = form.locator('input[name="brew"]')
            size = form.locator('select[name="size"]')
            note = form.locator('input[name="note"]')
            pickup = form.locator('input[name="pickup"]')
            assert proposal.input_value() == PROPOSAL, "the task's proposal is drawn"
            assert size.input_value() == "Средний", "the task's proposed option is drawn"
            expect(note).to_have_value("")
            expect(pickup).to_have_value("")

            mixed = form.locator('input[name="extras"]')
            expect(mixed).to_have_value(PREFILL)
            # Leave the proposal in place and append to it using the ordinary text control.
            mixed.press("ControlOrMeta+A")
            mixed.press("ArrowRight")
            page.keyboard.insert_text(ADDITION)
            expect(mixed).to_have_value(PREFILL + ADDITION)
            size.select_option(CHOSEN)
            cups = form.locator('input[name="cups"]')
            expect(cups).to_have_value("")
            cups.press("ArrowUp")  # the browser's own numeric stepper, not text entry
            expect(cups).to_have_value(VALUES["cups"])
            note.fill(REQUEST)
            pickup.fill(PICKUP)
            card.get_by_role("button", name="О чае").press("Enter")
            expect(form).to_have_count(0)
            order_tab = card.get_by_role("button", name="Заказ")
            order_tab.press("Enter")
            expect(order_tab).to_be_focused()
            expect(note).to_have_value(REQUEST)
            expect(pickup).to_have_value(PICKUP)
            expect(size).to_have_value(CHOSEN)
            expect(proposal).to_have_value(PROPOSAL)
            expect(mixed).to_have_value(PREFILL + ADDITION)
            expect(cups).to_have_value(VALUES["cups"])
            _replace_card(data_dir, card_id)
            form.locator('button[type="submit"]').click()
            expect(card.get_by_role('heading', name='Чай к вечеру', exact=True)).to_be_visible(timeout=30_000)
            assert _recorded_press(data_dir, card_id, timeout_sec=0) is None, "the stale revision was not an order"
            expect(note).to_have_value(REQUEST)
            expect(pickup).to_have_value(PICKUP)
            expect(size).to_have_value(CHOSEN)
            expect(proposal).to_have_value(PROPOSAL)
            expect(mixed).to_have_value(PREFILL + ADDITION)
            expect(cups).to_have_value(VALUES["cups"])
            form.locator('button[type="submit"]').click()
            feedback = card.locator("[data-widget-feedback]")
            expect(feedback).to_have_text("Sent ✓", timeout=30_000)
            card.scroll_into_view_if_needed()
            expect(card.get_by_role("heading", name="Чай к вечеру", exact=True)).to_be_in_viewport()
            expect(feedback).to_be_in_viewport()
            page.screenshot(path=str(evidence / "living-card-form-owner-words.png"), animations="disabled")
            row = _accepted_form_row(data_dir, card_id)
            carried = _show_form_readback(page, card, data_dir, row, evidence)
        finally:
            browser.close()

    # Read the very same accepted submission through the ordinary readers, without publishing any quote or relay.
    from pathlib import Path

    from ouroboros.answer_facts import living_card_input, row_source, row_words, word_spans
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.chat_references import reply_target
    from ouroboros.chronicle_quotes import quote_in
    from ouroboros.chronicle_import import row_lineage
    from ouroboros.dialogue_provenance import dialogue_text, quote_parts, quote_words, render_row_text
    from ouroboros.gateway import recall
    from ouroboros.owner_relay import origin_snapshot
    from ouroboros.tools.chronicle import _quote_resolver

    root, coords = Path(data_dir), row_address(row)
    address = f"row:{coords['chat_id']}@{coords['ts']}#{coords['row_sha256']}"  # recall prints the full digest
    fact = living_card_input(row, root)
    assert fact, "the recorded press is not readable as a card submission"
    assert fact["content"] == ENTERED_TEXT, fact
    assert fact["reply_to"]["submitted_values"] == VALUES, fact
    assert fact["reply_to"]["entered_fields"] == ENTERED_FIELDS, fact
    assert row_source(row, "", root) == "owner_mailbox", row
    assert row_words(row, root) == ENTERED_TEXT, row
    assert word_spans(fact["content"], fact["reply_to"]) == (REQUEST, PICKUP), fact

    import json

    from ouroboros.answer_facts import submission_evidence_lines

    [field_line] = [line for line in submission_evidence_lines(fact, opening=True)
                    if line.startswith("[Host record: submitted fields (JSON): ")]
    raw_values, raw_names = field_line.removeprefix("[Host record: submitted fields (JSON): ").removesuffix("]").split("; independently entered fields: ", 1)
    assert json.loads(raw_values) == VALUES and json.loads(raw_names) == ENTERED_FIELDS
    history = render_row_text(row, root=root)
    assert dialogue_text(row, root=root) == history
    assert history.startswith(ENTERED_TEXT + '\n' + field_line)
    assert history.splitlines().count(field_line) == 1
    snapshot = origin_snapshot(row, root)["input"]
    assert (snapshot["card_id"], snapshot["source_task_id"], snapshot["pressed"]) == (card_id, ASKING_TASK, "Submit")
    assert snapshot["content"] == ENTERED_TEXT and snapshot["form"] is True
    assert snapshot["submitted_values"] == VALUES and snapshot["entered_fields"] == ENTERED_FIELDS
    assert _quote_resolver(root, row_lineage(root))(coords) == ((REQUEST, PICKUP), "human")
    assert quote_words(row, root) == "", "two independent fields are not one continuous quotation"

    assert carried["source"]["address"] == format_address(coords) and carried["card_id"] == card_id
    assert carried["text"] == ENTERED_TEXT and carried["input_source"] == "owner_mailbox"
    assert carried["form"] is True and carried["submitted_values"] == VALUES
    assert carried["entered_fields"] == ENTERED_FIELDS
    crossing = "льда\nу"
    assert crossing in ENTERED_TEXT, "the denial probes a real join, not a string absent from the flat display"
    excluded = (crossing, PROPOSAL, CHOSEN, VALUES["extras"], PREFILL, ADDITION.strip(), VALUES["cups"],
                snapshot["pressed"])
    for spans in (quote_parts(row, root), word_spans(carried["text"], carried)):
        assert spans == (REQUEST, PICKUP)
        assert quote_in("льда", spans) and quote_in("окна", spans)
        assert all(not quote_in(phrase, spans) for phrase in excluded)
    _assert_carried_reading(root, row, coords["row_sha256"], excluded)

    reopened = recall.reopen(root, address)["row"]
    assert reopened["address"] == address
    fields = {field["name"]: field for field in reopened["fields"]}
    assert {name: field["text"] for name, field in fields.items() if field["speaker"] == "owner"} == {
        "entered note": REQUEST, "entered pickup": PICKUP,
    }
    for name, value in VALUES.items():
        field = fields[f"submitted {name}"]
        assert field["speaker"] == "host" and field["text"] == f"{name}: {value}"
        for scope in ({"room_id": "1"}, {}):
            query = [f'"{value}"']
            assert any(hit["address"] == address for hit in recall.search(root, query, scope)["rows"])
            owned = recall.search(root, query, {**scope, "voice": "owner"})
            assert any(hit["address"] == address for hit in owned["rows"]) == (name in ENTERED_FIELDS)
    preview = reply_target(root, {"address": address})
    assert preview["author"] == "System"
    assert all(value in preview["text"] for value in VALUES.values())
