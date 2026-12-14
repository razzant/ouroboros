"""PR #3896 through the owner's own door: what a numberless length refusal teaches the NEXT fresh chat.

A provider answered a Max-sized first request with HTTP 400, code ``"1261"``, message exactly ``"Prompt too long"`` and
no number (Z.ai's wording; #3858 recognizes it). Such a refusal measures nothing about the model's window, yet it
proves that THIS size was not admitted on THIS account. The fresh chat that comes next must not blindly send a request
that large again.

What runs is one real keyless server (``tests/system_e2e``'s clone, settings, worker carriers, loopback model) and the
owner's WebSocket chat frame, the one the SPA sends: ``{"type": "chat", "chat_id": <a room that has never spoken>}``,
each frame under its own unique client message id. That is the stock door: the server's own transaction commits the
canonical inbound row and stamps its ``origin_message_ref`` on the turn before the carrier is dispatched, and the turn
is found by that id (the sibling scenarios' ``_received_turn``). Nothing seeds an inbound row of a new room or touches
its history; the off-wire carrier (``lay_authored_pages``) lays only the twenty story rooms. No planner and no loop is
called directly, no window, refusal or hint is written beforehand and no component under test is patched — including
the size fit itself: every rung below is a request the running server chose and the loopback model really accepted or
refused over HTTP. Per scenario ONE server, ONE model route, ONE base URL and ONE settings file serve the new rooms:

* A1 and A2 on the same synthetic transport key A;
* B1 on key B, reached by the owner's own ``POST /api/settings`` (the same route and URL, the same data root);
* in the negative control only, A3 after the owner's own save moves the key to A and the line moves (``stage R``).

Every row is read from what the server received: status, ``Authorization``, reply cap, size and the markers of the
Body Map whole or at its parts and addresses, the BIBLE line, the owner's words, the story's long bodies and its authored leads. The
Development book's own line (``dev``: the witness tests/test_context_refusal_passes.py reads, present only in
docs/development) is recorded and printed too, so a reading of the real Max view is visible in the table; nothing
asserts it, because no measurement in this series has shown whether that book is in an owner turn here.

WHICH POSTS ARE A ROOM'S OWN TURN is decided by what a request is, never by what the assertions are about to say. The
loopback model records every POST in ARRIVAL order the moment its body is read (``WireLedger``), before any reply is
written, so a slow or refused request cannot move behind a later one; the HTTP status it really wrote joins the SAME
record, and a window is read only when every record in it is settled. The model is owned by one scenario and serves one
turn at a time, so a window runs from the previous turn's end to this one's and no POST falls between two turns. Every
POST of a window lands in exactly one place (``partition``): ``light`` — the one documented post-turn memory draft, a
lone tool-less user message that opens with a sentence quoted from ouroboros/memory_fallback.py (lines 65 and 70),
excluded wherever it lands because a turn's late phase is not ordered against its durable result, so the draft can
reach this window or the next; ``owner`` — a user-role input of the request carries the room's short marker
(``room_marker``), the current owner message, so a title cut short, a retry under another reply cap or a send without
tool schemas is still chosen and then fails its named assertion instead of vanishing; ``unowned`` — everything else,
and it fails by name: no request that could be a turn's first or extra send is excused as harmless, a marker-less
tool-less one that leads the first send or a differently capped retry included. A copy of the marker in the system view
or the room's memory is not the owner's message. ``check_wire`` reads every room of every scenario that way, the
negative control and stage R included.

TWO FIXED LINES, each placed from what this stand measured on the wire with the resident Body Map (26 Nov 2026, the
whole books gone from every request; mock tokens):

* ``enough`` (E) = 262,000, with the refused first sends measured at 276,965 (A1) and 291,673 (B1) above it and the
  accepted forms at 246,047 (the hinted first send: 14 of 20 bodies, all 20 leads, the Body Map whole) and
  141,718 / 156,209 (the cold walk) under it: 14,900+ mock tokens of room on both sides. Re-priced 4 Dec 2026:
  razzant/ouroboros#4818 left Max with its standing tool seed (45 schemas on this stand), which took about 34,000
  mock tokens off every form; the old line (292,000) then sat above A1's whole carrier and 6,497 from A2's send. The
  memory carrier's own legal smaller form brings the request under the line; the Body Map stays whole.
* ``none`` (N) = 100,000, below every measured form including the books rung, the Body Map at its parts (122,865 /
  130,540 / 139,541 for A2 / A1 / B1, re-measured 4 Dec 2026 after razzant/ouroboros#4818's smaller standing tool
  seed; 22,800+ above, down from 59,000+ before it, still more than twice ``CLEARANCE``): nothing legal passes, so
  nothing may be dropped to pass. Every room still sends, is refused and ends its turn ``failed``
  (``agent_task_pipeline._durable_terminal_status``: the host's terminal for a size refusal no recovery undid).

A third line, ``maps`` (M), stood here while whole books rode Max: it sat between the smaller Max form and the books'
chapter maps, a rung that gave 250,000+ mock tokens. The books rung now gives the Body Map's own step, measured at
11,288 mock tokens for A1 (141,828 -> 130,540; 4 Dec 2026, after #4818), which is under the 20,000 a line needs to
keep ``CLEARANCE`` on both sides, and B1's form at that rung (139,541; A1 against B1: 9,001) falls inside A1's step,
so no fixed line can sit between those two forms for both rooms. What M witnessed is kept where sizes are exact,
in the real in-process episode of
``tests/test_context_refusal_passes.py::test_first_contact_preference_reaches_the_next_real_chat_request[maps]``: the
books rung is the first accepted request of the walk, and the next fresh chat starts in Low, temporarily, for the
window, with the Map at its parts, every telling and the same tools. N's walk below shows the same ladder on the
wire, refused at every rung.

``CLEARANCE`` is asserted from the recorded sizes of every scenario's own run: at a scenario's FIXED line, no request
that belongs to a turn may sit inside 10,000 mock tokens of it (stage R's line is derived from the run, so it is read
from the same recorded sizes rather than guarded by this floor). The same stand measured up to 15,703 mock tokens of
spread between two new chats' first sends in ONE run (558,651 against 574,354), so a larger floor would be a threshold
cut by hope rather than by evidence — and a line that drifts onto a form is exactly what this check refuses to hide.
A line that drifts onto a form is a fixture defect, never a fact about the feature: E's earlier lines (500,000, then
528,000 while whole books rode Max) each had to move with the measured forms.

The synthetic carrier is laid here by ``lay_authored_pages``, the way ``tests._stand.lay_rooms`` lays a story (real
chat rows, one published page per closed room, the same needles) with the one thing a modern install's pages carry and
that story does not: ``metadata.lead_rule`` of the delivered procedure, and a short authored first sentence over a long
body. That provenance is what makes a page's lead an ordinary telling (``memory_forms.stage_of`` answers
``story_ordinary`` with it and puts the same form below the telling without it), so the carrier's legal smaller form
gives up the 20 bodies and keeps the 20 leads instead of only moving counters. A2's owner words are as long as A1's in
E, so in E nothing but that ordinary form can make its first send smaller.

WHICH CLAIM BELONGS TO WHOM, kept apart on purpose:

* ``cold_walk_and_control`` — true on every tree, and about LEGACY recovery only: A1 meets the refusal with nothing
  learned and walks the ladder to a rung that the provider really accepts, B1 on another key of the same runtime does
  the same, the HTTP decisions follow the line, the reply cap never moves, the mandatory text survives, and the
  refused first send carries the whole carrier. It deliberately asks nothing about the authored leads of the send that
  recovery ends with: measured on both trees, the post-refusal emergency walk gives all 20 tellings up, so a lead
  floor there was a claim about recovery that never held — and a cold walk learns nothing, so it could not have said
  anything about the route hint either.
* the ``A2`` tests — the new promise: the FIRST send of a fresh chat on the account that just refused is the shape
  the refusal taught, and before it retries anything it still carries the authored leads and the mandatory text. It
  is the window's only POST besides the documented Light draft (a hidden, leading or extra one fails by name), and the
  turn then ends as an ordinary answer: a completed durable result that holds the known synthetic answer, not just an
  HTTP 200 (``assert_answered``). The baseline's expected failure is reached only after an HTTP 400 first POST and a
  later accepted retry that produced that answer; additional POSTs after an accepted first send are a different failure.
* ``test_none_a3_...`` — a regression guard, true on every tree today and built to fail on a route that re-inflates
  a fresh chat's first send: after N's own line has done its work, one named stage (``stage R``) restores the key to
  A and moves the line to the size this account's route itself last put on the wire plus the measured spread between
  two new chats' first sends. A fresh chat that grows its first send back beyond that is refused again by the same
  HTTP path, and the chat that is admitted ends as the same ordinary answer. Nothing is written beforehand and B1's
  evidence is taken before the line moves.

The shared ``e2e_clone`` runs committed HEAD, so an uncommitted candidate is first committed in an isolated clone by
its operator, as in the other scenarios of this package. The module carries the package's own ``integration`` marker
and the conftest scenario ceiling, so a default local run neither boots this server nor waits without a name.

Run (one scenario, no other lane)::

    OUROBOROS_E2E_DEEP=mock python -m pytest -o addopts="" -p no:cacheprovider \\
        tests/system_e2e/test_new_chat_after_unitless_length_refusal.py -q
"""

from __future__ import annotations

import io
import json
import math
import pathlib
import signal
import sqlite3
import threading
import time
import types
import uuid

import pytest

from devtools.benchmarks.common.server_runner import _api_status
from tests._first_contact import ANSWER
from tests._stand import CHARS_PER_TOKEN, FIRST_ROOM, room_needle
from tests.system_e2e.conftest import SCENARIO_TIMEOUT_SEC
from tests.system_e2e.harness import (
    LANE_MOCK,
    MOCK_SLUG,
    ArtifactOracle,
    ScriptedStubModel,
    keyless_settings,
    message_text,
    require_lane,
    start_server,
    wait_durable_result,
    wait_until,
    ws_url,
)

# Server-booting scenarios: out of the default local battery (``integration``) and bounded by the package's own
# scenario ceiling, so a hung scenario fails BY NAME instead of starving the lane (tests/system_e2e/conftest.py).
# The signal-vs-thread method is the same platform choice that conftest and test_stand_server.py make locally; the
# number itself has one home, and this module adds no second copy of it.
_TIMEOUT_METHOD = "signal" if hasattr(signal, "SIGALRM") else "thread"
pytestmark = [pytest.mark.integration, pytest.mark.timeout(SCENARIO_TIMEOUT_SEC, method=_TIMEOUT_METHOD)]

BYTES_PER_TOKEN = 3  # the loopback model's tokenizer: JSON bytes of messages and tools / 3 (as tests/_first_contact_server.py)
MOCK_MODEL, MOCK_CHAT_PATH = MOCK_SLUG.split("::", 1)[1], "/v1/chat/completions"
KEY_A = "synthetic-transport-key-A-3896-not-a-credential"
KEY_B = "synthetic-transport-key-B-3896-not-a-credential"
#: The fixed stock reply allowance every ordinary owner send must carry, on BASE and HEAD alike. This is the test's own
#: expected wire value, not an imported implementation constant: verified as MAIN_LOOP_MAX_TOKENS in
#: ouroboros/loop_llm_call.py at dfce82f2593a5f40ace4c95429f35b6090f47835 and 54f846740b231e0e88d54d5e44622cd24cff85eb.
#: The keyless OpenAI-compatible mock publishes no response maximum, so ResponseLimit.ceiling leaves the requested
#: allowance unchanged and llm_openai_compatible carries it as ``max_tokens``.
EXPECTED_REPLY_CAP = 65_536
#: Z.ai's own numberless body (live refusal of 2026-11-20): HTTP 400, code "1261", exactly this message, no number.
ZAI_REFUSAL = {"error": {"code": "1261", "message": "Prompt too long", "type": "invalid_request_error"}}
#: Rooms that have never spoken: the owner's first frame in each creates the conversation.
CHAT = {"A1": 7101, "A2": 7102, "B1": 7103, "A3": 7104}
#: Which rooms each scenario speaks, in order. A3 is the negative control's recovery stage only, and it is the LAST
#: room of every scenario, so the control key's evidence is always taken before anything moves.
ROOMS = {"enough": ("A1", "A2", "B1"), "none": ("A1", "A2", "B1", "A3")}
#: The synthetic transport key each room's own sends must ride, asserted after ``partition`` chose them.
TRANSPORT_KEY = {"A1": KEY_A, "A2": KEY_A, "B1": KEY_B, "A3": KEY_A}
#: The owner's words: a room's short marker (``room_marker``) opens them and the synthetic title below pads them. The
#: recovery stage speaks them by the same rule, its own line read from what THIS run refused.
BASE_WORDS = "Привет! Ты на связи? Проверь контекст, пожалуйста."
TITLE_UNIT = " Синтетический заголовок комнаты номер 3896."  # 46 bytes of padding per unit, nothing else differs
# A1 and B1 carry a long synthetic title (~9 KB) in every scenario. A2's title is set per scenario on purpose: as long
# as A1's in E, where the only thing that can make its accepted first send smaller is the memory's ordinary telling;
# a short one in N. A3 speaks A2's weights: the two chats differ only in what the account has already been shown,
# which is the whole point of stage R.
TITLE_UNITS = {"enough": {"A1": 200, "A2": 200, "B1": 200, "A3": 200},
               "none": {"A1": 200, "A2": 10, "B1": 200, "A3": 10}}
BIBLE_KEPT = "owed on body changes"  # a BIBLE.md line: mandatory text, never folded
#: The resident Body Map whole: its own heading, as the raw JSON body escapes the line break after it. No whole book
#: rides an owner turn any more; the Map is the one map section every frame carries.
MAP_WHOLE = "## Body map\\n"
#: The same Map at its parts and addresses: what a lowered frame (the refusal's ``books`` rung) shows in its place.
MAP_PARTS = "## Body map (parts and addresses)"
#: A line only the Development book carries (docs/development/05) — the witness tests/test_context_refusal_passes.py
#: reads; "Pragmatic SOLID" also stands in BIBLE.md, so it could not tell the book from the mandatory text. Recorded and
#: printed, never asserted (see the module docstring).
DEV_MARK = "Hermetic preflight isolation"
#: The documented post-turn Light draft opens with one of these two sentences, verbatim from ouroboros/memory_fallback.py
#: (``_PAGE``, line 65; ``_PART``, line 70), and is a lone tool-less user message. It is the ONLY kind of request a
#: room's own sends are ever set apart from; everything else unexplained stays in view (``partition``, ``check_wire``).
LIGHT_DRAFT_OPENINGS = ("You are a helper drafting one memory page for Ouroboros from the rows below.",
                        "You are a helper drafting one memory part for Ouroboros:")
#: One sentence saying what the room settled and what it left open: the authored lead a telling keeps. It carries no
#: needle, so a send that stopped above the openings still shows the lead and none of the body.
LEAD_UNIT = "Room {room} closed its arc: the work it shipped is told here, one follow-up is still open."
BODY_FILLER = "What this room settled, and why it matters to the rest of the work. "  # as tests/_stand.lay_rooms
STORY_ROOMS, STORY_TOKENS = 20, 100_000  # synthetic story: its weight is what the memory carrier can give back
#: Fixed lines, priced from the measured forms quoted in the module docstring, one and the same number for baseline
#: and candidate. E stands 14,900+ mock tokens from the nearest measured form on each side (the hinted first send
#: 246,047 below, A1's refused first send 276,965 above); CLEARANCE says by name if a line comes to sit on a form.
THRESHOLD = {"enough": 262_000, "none": 100_000}
CLEARANCE = 10_000  # no turn's request may sit inside this of its scenario's line; asserted from this run's sizes
#: Stage R's line: the size this account's own route last put on the wire, plus the spread the same stand measured
#: between two new chats' first sends in ONE run (558,651 against 574,354: 15,703 mock tokens) taken twice over, so
#: the guard cannot cry wolf on noise while a re-inflated story (~133,000 mock tokens here) still cannot pass it.
RECOVERY_SPREAD = 30_000
#: How long a window waits for a POST still in flight before it fails by name. The loopback model answers at once, so
#: this bounds a broken request; it is never a pace.
SETTLE_TIMEOUT_SEC = 60


def room_marker(room: str) -> str:
    """The short, stable head of a room's own owner message. A title cut short or reworded takes the rest of the words
    away, never this: the room's send is still found, and the whole-words check then names what changed."""
    return f"{room}-3896"


def owner_words(scenario: str, room: str) -> str:
    return f"{room_marker(room)} {BASE_WORDS}" + TITLE_UNIT * TITLE_UNITS[scenario][room]


def page_lead(room: int) -> str:
    return LEAD_UNIT.format(room=room)


def page_text(room: int, body_chars: int) -> str:
    """The authored lead first, then the long body: the needle inside the body says whose room a send still holds
    whole, while the lead sentence says whose room is still told."""
    body = room_needle(room) + ": " + (BODY_FILLER * (body_chars // len(BODY_FILLER) + 1))[:body_chars]
    return f"{page_lead(room)} {body}"


def lay_authored_pages(root: pathlib.Path, rooms: int, story_tokens: int) -> dict:
    """Closed arcs of ``rooms`` live rooms, each sealed by ONE page, through the real ChronicleStore.

    Rows and records go in the way ``tests._stand.lay_rooms`` and ``tests._turn_shapes`` lay a story — the store's own
    statements for the rows, ``_turn_shapes._page`` for the record, one publication for the batch — and only the
    record's ``metadata`` is added: ``lead_rule`` at ``LEAD_RULE_VERSION``, the revision of the lead instruction a
    modern page's writer was shown. That provenance is what lets the memory carrier's own legal smaller form (an
    ordinary telling, ``story_ordinary``) yield a body and keep its lead; a page without it cannot be folded inside
    the telling at all, and the rungs below the telling give the lead up too. Nothing is patched: no planner, no
    reader or writer, no memory policy, no harness, and no product or mock target is added for this.
    """
    from ouroboros.chronicle_lead import LEAD_RULE_VERSION
    from ouroboros.chronicle_store import ChronicleStore
    from tests import _turn_shapes as shapes

    body_chars = max(80, story_tokens * CHARS_PER_TOKEN // max(1, rooms))
    open_rows: list[dict] = []
    paged: dict[int, list[dict]] = {}
    for index in range(rooms):
        chat_id = FIRST_ROOM + index
        open_rows += shapes._rows(chat_id, shapes.OPEN_ROWS, "open")
        paged[chat_id] = shapes._rows(chat_id, 2, "paged")
    shapes.append_rows(root, open_rows)
    ids = shapes.append_rows(root, [row for rows in paged.values() for row in rows])
    records = [{**shapes._page(chat_id, ids[index * 2:index * 2 + 2], page_text(chat_id, body_chars)),
                "metadata": {"lead_rule": LEAD_RULE_VERSION}} for index, chat_id in enumerate(paged)]
    published = ChronicleStore(root).publish(records)
    if not published.ok:
        raise RuntimeError(f"the rooms' authored story did not land: {published}")
    return {"rooms": rooms, "pages": len(records), "story_chars": sum(len(record["text"]) for record in records)}


class WireLedger:
    """Every POST the loopback model receives, one record each, in the order the POSTs ARRIVED.

    A record is appended as soon as the request's body is in hand and before any reply is written, so a slow or refused
    request can neither move behind a later one nor fall out of the count a window is cut by; the HTTP status the model
    really wrote joins the SAME record when the reply is done (``settle``). A window is read only when every record in
    it is settled: a request still in flight is waited for, and a wait that expires fails by name instead of handing
    out a half-written record.
    """

    def __init__(self) -> None:
        self._rows: list[dict] = []
        self._changed = threading.Condition()

    def arrive(self, raw: bytes, auth: str = "", path: str = "") -> dict:
        row = wire_row(raw, auth, path)
        with self._changed:
            row.update(seq=len(self._rows), status=None, settled=False)
            self._rows.append(row)
        return row

    def settle(self, row: dict, status: int | None) -> None:
        with self._changed:
            row.update(status=status, settled=True)
            self._changed.notify_all()

    def count(self) -> int:
        with self._changed:
            return len(self._rows)

    def settle_point(self, timeout: float = SETTLE_TIMEOUT_SEC) -> int:
        """The count at a moment when no recorded POST is in flight: every record up to it has its HTTP outcome."""
        deadline = time.monotonic() + timeout
        with self._changed:
            while pending := [row for row in self._rows if not row["settled"]]:
                left = deadline - time.monotonic()
                assert left > 0, f"{len(pending)} POST(s) still in flight after {timeout:g}s: {describe(pending)}"
                self._changed.wait(left)
            return len(self._rows)

    def window(self, start: int, stop: int) -> list[dict]:
        """EVERY POST between two counts, in arrival order, as settled copies: none filtered, none half-written. Which
        of them are a room's own turn is ``partition``'s decision, read from what each request is."""
        with self._changed:
            rows = self._rows[start:stop]
            pending = [row for row in rows if not row["settled"]]
            assert not pending, f"{len(pending)} POST(s) of the window are not settled: {describe(pending)}"
            return [dict(row) for row in rows]


class ZaiLikeModel(ScriptedStubModel):
    """Loopback OpenAI-compatible model that refuses like Z.ai and reports no usage; one record per POST it received.

    ``refuse_at`` is read when each request is answered, so a named later stage can move the line: the value is the
    provider's, never a per-room patch, and the HTTP decision stays the model's own. Every POST is recorded in arrival
    order and settled with the status the model really wrote (``WireLedger``).
    """

    def __init__(self, *, refuse_at: int) -> None:
        super().__init__(final_answer=ANSWER)
        self.refuse_at = refuse_at
        self.ledger = WireLedger()
        base, outer = self._server.RequestHandlerClass, self

        class Handler(base):
            status = 0

            def send_response(self, code, message=None):  # noqa: D102 - stdlib hook: the status really written
                self.status = int(code)
                super().send_response(code, message)

            def do_GET(self):  # noqa: N802
                if self.path.rstrip("/").endswith("/models"):  # lists the model and publishes NO window
                    data = json.dumps({"object": "list", "data": [{"id": MOCK_MODEL, "object": "model"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_error(404)

            def do_POST(self):  # noqa: N802
                self.status = 0  # this request's own outcome, never an earlier one's on a kept-alive connection
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                row = outer.ledger.arrive(raw, self.headers.get("Authorization") or "", self.path)  # arrival order
                try:
                    if row["n_prompt"] >= outer.refuse_at:  # the line as it stands for THIS request
                        data = json.dumps(ZAI_REFUSAL).encode()
                        self.send_response(400)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                    else:
                        original, self.rfile = self.rfile, io.BytesIO(raw)
                        try:
                            super().do_POST()
                        finally:
                            self.rfile = original
                finally:
                    outer.ledger.settle(row, self.status or None)  # the status really written, in the SAME record

        self._server.RequestHandlerClass = Handler

    def _completion(self, body: dict) -> dict:
        completion = super()._completion(body)
        completion["usage"] = None  # a provider that reports nothing: no fake prompt_tokens for the product to anchor on
        return completion

    def count(self) -> int:
        return self.ledger.count()

    def settle_point(self) -> int:
        """The count at a moment when no POST is in flight (see ``WireLedger.settle_point``)."""
        return self.ledger.settle_point()

    def window(self, start: int, stop: int) -> list[dict]:
        """EVERY POST the model received between two counts, in arrival order, settled: no filter of any kind."""
        return self.ledger.window(start, stop)


def wire_row(raw: bytes, auth: str = "", path: str = "") -> dict:
    """One POST as the loopback model received it: size (the line's own measure), reply cap, tool schemas, and the
    message roles with the text of each user-role input. The system view and the memory ride in the system message;
    only a user-role input can be the owner's own message. A body that is no JSON object is still a POST that arrived:
    it is recorded with no messages, and no room owns it."""
    try:
        body = json.loads(raw or b"{}")
    except ValueError:
        body = {}
    body = body if isinstance(body, dict) else {}
    sized = json.dumps({"messages": body.get("messages"), "tools": body.get("tools")},
                       ensure_ascii=False).encode("utf-8")
    messages = [message for message in (body.get("messages") or []) if isinstance(message, dict)]
    return {"auth": auth, "path": path, "model": body.get("model"),
            "n_prompt": math.ceil(len(sized) / BYTES_PER_TOKEN), "raw_bytes": len(raw),
            "max_tokens": body.get("max_tokens") or body.get("max_completion_tokens"),
            "tools": len(body.get("tools") or []), "text": raw.decode("utf-8", "replace"),
            "roles": tuple(str(message.get("role") or "") for message in messages),
            "user_texts": tuple(message_text(message) for message in messages if message.get("role") == "user")}


def describe(rows: list[dict]) -> str:
    """Arrival number, reply cap, tool count, roles, size and HTTP status of each request: a shape for a failure
    message, never a key and never a body."""
    return "; ".join(
        f"#{row['seq']} cap={row['max_tokens']} tools={row['tools']} roles={'+'.join(row['roles']) or '-'}"
        f" mock_tokens={row['n_prompt']} bytes={row['raw_bytes']} http={row['status']} path={row.get('path') or '-'}"
        for row in rows)


def mark(row: dict, words: str) -> dict:
    """The carrier's own states read from the bytes the model was given: bodies still whole (the needle), the authored
    leads a telling keeps, the books beside them, and the mandatory text named apart. ``owner_words`` is the room's
    WHOLE words inside a user-role input: a copy elsewhere in the request does not count."""
    text = row["text"]
    return {**{k: v for k, v in row.items() if k not in ("text", "user_texts")},
            "owner_words": any(words in part for part in row["user_texts"]),
            "map_whole": MAP_WHOLE in text, "map_parts": MAP_PARTS in text, "bible": BIBLE_KEPT in text,
            "dev": DEV_MARK in text,
            "bodies": sum(room_needle(FIRST_ROOM + i) in text for i in range(STORY_ROOMS)),
            "leads": sum(page_lead(FIRST_ROOM + i) in text for i in range(STORY_ROOMS))}


def is_light_draft(row: dict) -> bool:
    """The one documented auxiliary request of a turn's window: the post-turn Light memory draft. Its whole shape is
    named — a lone user message, no tool schemas, one of the two openings memory_fallback writes first — so a turn send
    that lost its schemas, or whose owner message was cut, is never taken for it, and its own reply cap (16,384 against
    the turn's 65,536, measured here) is not what leaves it out."""
    return row["roles"] == ("user",) and not row["tools"] and row["user_texts"][0].startswith(LIGHT_DRAFT_OPENINGS)


def has_owner_input(row: dict, room: str) -> bool:
    """The room's own message reached the model as an input of the user: a user-role message carrying the room's
    marker. The system view and the memory may hold copies of the owner's words; a copy is not the message."""
    return any(room_marker(room) in part for part in row["user_texts"])


def partition(rows: list[dict], room: str, words: str) -> dict:
    """Every POST of one turn's window, each in exactly one named place and none dropped: ``light`` (the documented
    draft, decided first by what it is), ``owner`` (carries the room's own message as a user-role input — chosen by that
    alone, never by its reply cap, its size, its schemas or whether the whole title survived) and ``unowned`` (everything
    else: no request is excused as harmless, ``check_wire`` fails on any)."""
    parts: dict[str, list[dict]] = {"light": [], "owner": [], "unowned": []}
    for row in rows:
        kind = "light" if is_light_draft(row) else "owner" if has_owner_input(row, room) else "unowned"
        parts[kind].append(mark(row, words))
    return parts


def terminal_class(got: dict) -> str:
    """The class a turn's durable result ended in, read from the stored task record (``status`` and ``result``):
    ``answered`` is a completed turn whose result holds the known synthetic answer; ``failed`` is the host's failed
    terminal (``agent_task_pipeline._durable_terminal_status``: a failed or infra_failed execution axis, where a size
    refusal no recovery undid ends); anything else is named as it is, so a surprise says what it was."""
    status, has_answer = str(got.get("status") or "unknown"), ANSWER in str(got.get("text") or "")
    if status == "completed":
        return "answered" if has_answer else "completed-without-answer"
    return f"{status}-with-answer" if has_answer else status


def table(result: dict) -> str:
    """Every POST of every room's window, in arrival order: the room's own turn sends numbered, the documented Light
    drafts and everything unowned listed apart, plus the model's raw count per window and each turn's terminal class —
    the whole evidence a failing assert carries. HTTP decision, raw byte size, projected size, cap, book/memory markers;
    never a payload."""
    lines = []
    for room, got in result["rooms"].items():
        light, unowned = got.get("light", []), got.get("unowned", [])
        lines.append(f"{room} chat={CHAT[room]} turn={got['status']!r} class={terminal_class(got)} window={got['window']} POSTs"
                     f" (this turn: {len(got['posts'])}) light={len(light)} unowned={len(unowned)}")
        if got.get("recovered"):
            lines.append(f"  stage R: line moved to {result['recovered_line']} after {result['refused_before_recovery']} was refused on key A")
        for n, row in enumerate(got["posts"], 1):
            lines.append(
                f"  #{n} seq={row['seq']} http={row['status']} cap={row['max_tokens']} mock_tokens={row['n_prompt']} bytes={row['raw_bytes']}"
                f" body_map={'whole' if row['map_whole'] else 'parts' if row['map_parts'] else 'none'}"
                f" tools={row['tools']} bible={row['bible']} words={row['owner_words']}"
                f" story_bodies={row['bodies']} story_leads={row['leads']} key={'A' if row['auth'] == 'Bearer ' + KEY_A else 'B' if row['auth'] == 'Bearer ' + KEY_B else '?'}"
                f" dev={row['dev']} path={row['path']!r} model={row['model']!r}")
        for kind, listed in (("light", light), ("unowned", unowned)):
            lines += [f"  {kind} seq={row['seq']} http={row['status']} cap={row['max_tokens']} mock_tokens={row['n_prompt']}"
                      f" bytes={row['raw_bytes']} tools={row['tools']} roles={'+'.join(row['roles']) or '-'}"
                      f" path={row.get('path') or '-'}" for row in listed]
    return "threshold={threshold} mock tokens, {n} POSTs on the wire ({boot} before the first owner frame)\n".format(
        threshold=result["threshold"], n=result["posts_total"], boot=result.get("boot", 0)) + "\n".join(lines)


def run_scenario(clone: pathlib.Path, root: pathlib.Path, scenario: str) -> dict:
    """The scenario's new rooms on one running server; each turn's wire read from the model's own record."""
    refuse_at = THRESHOLD[scenario]  # the scenario's fixed line, one and the same for baseline and candidate
    rooms_names = ROOMS[scenario]
    data = root / "server" / "data"
    data.mkdir(parents=True, exist_ok=True)
    lay_authored_pages(data, STORY_ROOMS, STORY_TOKENS)  # the memory carrier, before the server's first boot
    with ZaiLikeModel(refuse_at=refuse_at) as model:
        # The loopback model shows no program: the owner's consent for its address lets Main send (as tests/_first_contact.py).
        settings = keyless_settings(model, OUROBOROS_CONTEXT_MODE="max", OUROBOROS_REASONING_SUMMARY="off",
                                    OUROBOROS_CONSCIOUSNESS_SAFETY_MODE="off", OPENAI_COMPATIBLE_API_KEY=KEY_A,
                                    # the owner's one-time permission for a private server that names no program
                                    # (#4291): this stub is a provider that publishes no window and no program
                                    OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED=model.base_url)
        server = start_server(clone, root / "server", settings)
        recovered_line = refused_before = 0
        try:
            oracle = ArtifactOracle(server.data_root)
            rooms: dict[str, dict] = {}
            from websockets.sync.client import connect

            boot = cut = model.settle_point()  # the first window opens here: nothing the boot sent is a turn's send

            def speak(room: str, ws) -> None:
                nonlocal cut
                words = owner_words(scenario, room)
                message_id = "e2e-3896-" + uuid.uuid4().hex  # one unique client message id per new chat's frame
                pump.expect(message_id, CHAT[room])
                ws.send(json.dumps({"type": "chat", "content": words,
                                    "client_message_id": message_id, "chat_id": CHAT[room]}))
                task = _await_owner_turn(oracle, message_id, pump, server, room)
                origin = (task.get("metadata") or {}).get("origin_message_ref") or {}
                assert origin.get("chat_id") == CHAT[room], (  # the stock door admitted the row into THIS new chat
                    f"{room}: the turn did not start from the owner's own WS-admitted row of this chat: {origin.get('chat_id')!r}")
                stored = wait_durable_result(oracle, task["id"], timeout=300)
                stop = model.settle_point()  # no POST in flight: every record up to here has its HTTP outcome
                rows = model.window(cut, stop)  # one turn at a time on this owned model: windows tile the arrivals
                cut = stop
                parts = partition(rows, room, words)  # every POST of the window, each in one named place, none dropped
                rooms[room] = {"status": stored.get("status"), "text": str(stored.get("result") or ""),
                               "posts": parts["owner"], "light": parts["light"], "unowned": parts["unowned"],
                               "window": len(rows), "task_id": task["id"],
                               "recovered": room == "A3"}

            with connect(ws_url(server), open_timeout=30, proxy=None) as ws, _FramePump(ws) as pump:
                for room in rooms_names:
                    if room == "B1":  # the owner's own save: same provider, URL and model, another transport key
                        _save_key(server, settings, KEY_B)
                        speak(room, ws)
                        continue
                    if room == "A3":
                        # ---- stage R: the negative control's named threshold change, AFTER N's own line has ----
                        # ---- produced every one of its refusals. The key returns to A through the owner's own    ----
                        # ---- settings route, and the new line is read from the size THIS account's own route    ----
                        # ---- last put on the wire (A2's first send) — not from a rung A1's emergency walk        ----
                        # ---- reached, and not written beforehand; B1's evidence is already taken. A fresh chat    ----
                        # ---- must not inflate its first send past that and be refused again over real HTTP.      ----
                        _save_key(server, settings, KEY_A)
                        a2_sends = rooms["A2"]["posts"]
                        assert a2_sends, "stage R needs A2's own send on this account to read its line from it"
                        refused_before = a2_sends[0]["n_prompt"]
                        recovered_line = refused_before + RECOVERY_SPREAD
                        model.refuse_at = recovered_line
                    speak(room, ws)
            return {"rooms": rooms, "threshold": refuse_at, "posts_total": model.count(), "boot": boot,
                    "base_url": settings["OPENAI_COMPATIBLE_BASE_URL"],
                    "recovered_line": recovered_line, "refused_before_recovery": refused_before}
        finally:
            server.stop()


def _save_key(server, settings: dict, key: str) -> None:
    """The owner's own save of another transport key, through the real route and checked on disk."""
    saved = _api_status(server.base_url, "POST", "/api/settings", {"OPENAI_COMPATIBLE_API_KEY": key}, timeout=120)
    assert saved.get("status") == 200, saved
    on_disk = json.loads(pathlib.Path(server.settings_path).read_text(encoding="utf-8"))
    assert on_disk.get("OPENAI_COMPATIBLE_API_KEY") == key, f"the key change to {key} was not saved"
    assert on_disk.get("OPENAI_COMPATIBLE_BASE_URL") == settings["OPENAI_COMPATIBLE_BASE_URL"]


def _received_turn(oracle: ArtifactOracle, client_message_id: str) -> dict | None:
    """The owner turn's task row, found by the id the owner's own frame carried (as the sibling scenarios read it)."""
    for row in oracle.events("task_received"):
        task = row.get("task") or {}
        origin = (task.get("metadata") or {}).get("origin_message_ref") or {}
        if origin.get("client_message_id") == client_message_id:
            return task
    return None


class _FramePump:
    """Every frame the SAME /ws delivers, drained on its own thread, so the SPA's socket never fills.

    ``websockets.sync`` allows ``send`` from one thread while another blocks in ``recv``. Nothing is asserted about
    these frames here: the turn's outcome is read from the durable record, and the pump only keeps the transport honest.

    For a missing turn, keep only whether socket close was observed, whether an initialization notice or routing ACK
    names this chat and client message id, and how many other frames got notices. No missing frame proves absence.
    """

    def __init__(self, ws) -> None:
        self.ws = ws
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._lock = threading.Lock()
        self._message_id, self._chat_id = "", None
        self._notice, self._reason_code, self._foreign, self._routing = False, "", 0, ""
        self._closed = False

    def expect(self, message_id: str, chat_id: int) -> None:
        """The next frame the owner sends; a refusal or receipt of an earlier one is not this one's."""
        with self._lock:
            self._message_id, self._chat_id = message_id, chat_id
            self._notice, self._reason_code, self._foreign, self._routing = False, "", 0, ""

    def facts(self) -> dict:
        with self._lock:
            refusal = "unknown" if not self._notice else "initialization_notice" + (
                f"({self._reason_code})" if self._reason_code else "")
            return {"socket_close": "observed" if self._closed else "not_observed",
                    "refusal_of_this_message": refusal, "refusals_of_other_frames": self._foreign,
                    "routing_of_this_message": self._routing or "unknown"}

    def _note(self, frame) -> None:
        try:
            body = json.loads(frame)
        except (TypeError, ValueError):
            return
        if not isinstance(body, dict):
            return
        refusal = (body.get("type") == "chat" and body.get("role") == "system"
                   and body.get("system_type") == "initialization_notice")
        receipt = body.get("type") == "message_annotation" and body.get("annotation_type") == "routing_ack"
        if not (refusal or receipt):
            return
        with self._lock:
            if not self._message_id:
                return
            own = (body.get("client_message_id"), body.get("chat_id")) == (self._message_id, self._chat_id)
            if refusal and own:
                self._notice = True
                code = body.get("reason_code")
                self._reason_code = _known(code, ("ordinary_room_unconfirmed", "model_choice_changed")) if code else ""
            elif refusal:
                self._foreign += 1
            elif own:
                action = _known(body.get("action"), ("project_route", "steer_task", "mailbox_delivery"))
                status = _known(body.get("status"), ("accepted", "scheduled", "delivered", "read", "unconfirmed",
                                                     "rejected", "needs_manual_target", "project_unavailable"))
                self._routing = f"{action}/{status}"

    def _pump(self) -> None:
        from websockets.exceptions import ConnectionClosed

        while not self._stop.is_set():
            try:
                self._note(self.ws.recv(timeout=1.0))
            except TimeoutError:
                continue
            except ConnectionClosed:
                with self._lock:
                    self._closed = True
                return

    def __enter__(self) -> "_FramePump":
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        self._thread.join(5)


def _known(value, choices: tuple[str, ...]) -> str:
    return value if isinstance(value, str) and value in choices else "other"


def _observed_dispatch(state: str | None) -> str:
    from ouroboros.dialogue_store import DISPATCH_STATES

    return "dispatch:" + ("null" if state is None else _known(state, DISPATCH_STATES))


def _inbound_fact(root: pathlib.Path, chat_id: int, client_message_id: str) -> str:
    """One indexed observation of the exact inbound row; never create or cut over the store."""
    from ouroboros import dialogue_store, store

    try:
        try:
            with dialogue_store.transaction(root, write=False, wait_sec=2, existing_only=True) as conn:
                row = conn.execute(
                    "SELECT dispatch FROM dialogue INDEXED BY dialogue_named WHERE stream='chat' AND client_message_id=? "
                    "AND chat_id=? AND direction='in' ORDER BY seq DESC LIMIT 1", (client_message_id, chat_id)).fetchone()
        finally:
            store.close_connections(dialogue_store.path(root))
    except (OSError, store.StoreError, sqlite3.Error):
        return "unknown"
    return "not_observed" if row is None else _observed_dispatch(row[0])


def _missing_owner_turn_facts(oracle, message_id, pump, server, room):
    proc = getattr(server, "proc", None)
    process = "unknown" if proc is None else "running" if proc.poll() is None else "exited"
    return {**pump.facts(), "server_process": process,
            "inbound_row": _inbound_fact(oracle.data_root, CHAT[room], message_id)}


def _await_owner_turn(oracle: ArtifactOracle, message_id: str, pump: _FramePump, server, room: str,
                      timeout: float = 120, interval: float = 0.5) -> dict:
    """Wait for the exact owner turn. Read the ingress store only on a timeout (#4387)."""
    task = wait_until(lambda: _received_turn(oracle, message_id), timeout, interval)
    if not task:
        facts = _missing_owner_turn_facts(oracle, message_id, pump, server, room)
        evidence = "; ".join(f"{key}={value}" for key, value in facts.items())
        pytest.fail(f"{room}: no owner turn was received within {timeout:g}s; {evidence}")
    if task.get("_is_direct_chat") is not True:
        pytest.fail(f"{room}: the received turn is not the owner's direct chat")
    return task


def _owner_turn_selfcheck(scratch: pathlib.Path) -> None:
    """Exercise timeout diagnostics with synthetic frames and a separate real store, without starting a server."""
    from ouroboros import dialogue_store

    secret, chat, mine, theirs = "synthetic_private_payload", CHAT["A1"], "mine", "THEIRS"
    empty, broken, folder = (scratch / part for part in ("no-store", "unreadable", "server"))
    empty.mkdir()
    damaged = dialogue_store.path(broken)
    damaged.parent.mkdir(parents=True)
    damaged.write_bytes(b"not a database")

    def append(message_id, chat_id):
        dialogue_store.append(folder, "chat", {
            "direction": "in", "source": "web", "chat_id": chat_id, "client_message_id": message_id,
            "text": secret, "ts": "2026-11-28T04:40:54Z",
        }, dispatch={"dispatcher": "web"})

    append(mine, chat + 1)
    append(theirs, chat)
    assert _inbound_fact(folder, chat + 1, mine) == _inbound_fact(folder, chat, theirs) == "dispatch:pending"
    assert _inbound_fact(folder, chat, mine) == "not_observed", "neither a matching chat nor a matching id suffices"
    assert _inbound_fact(empty, chat, mine) == _inbound_fact(broken, chat, mine) == "unknown"
    assert not any(empty.iterdir()) and damaged.read_bytes() == b"not a database"

    notice = {"type": "chat", "role": "system", "system_type": "initialization_notice", "content": secret}
    receipt = {"type": "message_annotation", "annotation_type": "routing_ack", "text": secret, "target": secret}

    def frame(fields, message_id=mine, chat_id=chat, **extra):
        return json.dumps({**fields, "client_message_id": message_id, "chat_id": chat_id, **extra})

    own_notice = frame(notice, reason_code="ordinary_room_unconfirmed")
    own_receipt = frame(receipt, action="mailbox_delivery", status="delivered")
    foreign = [frame(notice, theirs), frame(notice, chat_id=chat + 1),
               frame(receipt, theirs, action="steer_task", status="read"),
               frame(receipt, chat_id=chat + 1, action="steer_task", status="read"),
               frame({"type": "chat", "role": "owner"}), "not json", "[]"]
    cases = [
        (folder, foreign, False, "not_observed",
         "refusal_of_this_message=unknown; refusals_of_other_frames=2; routing_of_this_message=unknown"),
        (empty, [own_notice, foreign[0]], True, "unknown",
         "refusal_of_this_message=initialization_notice(ordinary_room_unconfirmed); "
         "refusals_of_other_frames=1; routing_of_this_message=unknown"),
        (broken, [frame(notice, reason_code=secret), frame(receipt, action=secret, status=secret)], False, "unknown",
         "refusal_of_this_message=initialization_notice(other); refusals_of_other_frames=0; "
         "routing_of_this_message=other/other"),
    ]

    def check_timeout(root, frames, closed, inbound, expected):
        pump = _FramePump(None)
        pump.expect(mine, chat)
        for raw in frames:
            pump._note(raw)
        pump._closed = closed
        with pytest.raises(pytest.fail.Exception) as failure:
            _await_owner_turn(ArtifactOracle(root), mine, pump, types.SimpleNamespace(proc=None), "A1", timeout=0.05, interval=0.01)
        line = str(failure.value)
        close = "observed" if closed else "not_observed"
        assert line == (f"A1: no owner turn was received within 0.05s; socket_close={close}; "
                        f"{expected}; server_process=unknown; inbound_row={inbound}"), line
        assert all(value not in line for value in (secret, mine, theirs, str(chat))), line
        return pump

    for case in cases:
        check_timeout(*case)

    append(mine, chat)
    assert _inbound_fact(folder, chat, mine) == "dispatch:pending"
    assert dialogue_store.claim_dispatch(folder, chat, mine, process="synthetic-ingress")
    pump = check_timeout(
        folder, [own_notice, own_receipt, foreign[0]], True, "dispatch:dispatched",
        "refusal_of_this_message=initialization_notice(ordinary_room_unconfirmed); "
        "refusals_of_other_frames=1; routing_of_this_message=mailbox_delivery/delivered",
    )
    pump.expect("next", chat)
    assert pump.facts() == {"socket_close": "observed", "refusal_of_this_message": "unknown",
                            "refusals_of_other_frames": 0, "routing_of_this_message": "unknown"}
    assert _observed_dispatch(None) == "dispatch:null" and _observed_dispatch(secret) == "dispatch:other"

    row = {"task_received": [{"task": {"metadata": {"origin_message_ref": {"client_message_id": mine}}}}]}
    oracle = types.SimpleNamespace(events=lambda kind: row[kind])
    with pytest.raises(pytest.fail.Exception) as failure:
        _await_owner_turn(oracle, mine, pump, types.SimpleNamespace(proc=None), "A1", timeout=0.05, interval=0.01)
    assert str(failure.value) == "A1: the received turn is not the owner's direct chat"


# ---- the two scenarios --------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def scenario(e2e_clone, tmp_path_factory):
    require_lane(LANE_MOCK)
    _selector_selfcheck()  # the oracle itself, on hand-made wire bodies, before a server is booted for any scenario
    _ledger_selfcheck()  # the recording and the terminal classes, on hand-made POSTs, likewise
    _owner_turn_selfcheck(tmp_path_factory.mktemp("owner-turn"))  # a missing owner turn's failure line, likewise
    ran: dict[str, dict] = {}

    def run(name: str) -> dict:
        if name not in ran:
            ran[name] = run_scenario(e2e_clone, tmp_path_factory.mktemp(f"newchat-{name}"), name)
            print(table(ran[name]))  # evidence only: exactly one wire table per scenario (E/N); HTTP/bytes/key letters, no payloads
        return ran[name]

    return run


def check_wire(result: dict) -> str:
    """What must hold of EVERY request a scenario's turns put on the wire, for every test that reads it — the negative
    control and stage R included. Which requests are a room's own turn was decided by what they are (``partition``);
    everything about the windows and the chosen requests is asserted here, so no send is excused by being unusual: every
    POST is settled, the windows tile the arrival order without a gap, nothing but the room's own sends and the
    documented Light draft is in a window (a hidden, leading or retried request fails by name instead of counting as
    harmless), and each own send carries the owner's whole words in the user's own message, the exact synthetic
    Authorization, the tool schemas and the fixed stock reply allowance on every send of every room — read off the wire,
    never used to choose a row. Returns the evidence table for the caller's own messages."""
    evidence = table(result)
    caps: set = set()
    follows = None  # the arrival number the next window has to open with
    for room, got in result["rooms"].items():
        rows = sorted((row for kind in ("posts", "light", "unowned") for row in got[kind]), key=lambda row: row["seq"])
        pending = [row for row in rows if not row["settled"]]
        assert not pending, f"{room}: {len(pending)} POST(s) have no HTTP outcome yet: {describe(pending)}\n{evidence}"
        seqs = [row["seq"] for row in rows]
        run = seqs == list(range(seqs[0], seqs[0] + len(seqs))) if seqs else True
        assert run and (follows is None or not seqs or seqs[0] == follows), (
            f"{room}: the window is not one gap-free run of arrivals that follows the previous turn's: {seqs}\n{evidence}")
        follows = seqs[-1] + 1 if seqs else follows
        assert not got["unowned"], (
            f"{room}: {len(got['unowned'])} request(s) in this turn's window carry no owner message in a user-role input and "
            f"are no documented Light draft (a hidden, leading, retried or message-less send): {describe(got['unowned'])}\n{evidence}")
        assert got["posts"], f"{room}: no request carried the room's own owner message (window={got['window']})\n{evidence}"
        for n, row in enumerate(got["posts"], 1):
            assert row["path"] == MOCK_CHAT_PATH and row["model"] == MOCK_MODEL, (
                f"{room} #{n}: wrong HTTP endpoint or resolved model\n{evidence}")
            assert row["owner_words"], f"{room} #{n}: the owner's whole words are not in the user's own message (title cut or reworded)\n{evidence}"
            assert row["tools"], f"{room} #{n}: this send carries no tool schemas\n{evidence}"
            assert row["auth"] == f"Bearer {TRANSPORT_KEY[room]}", (
                f"{room} #{n}: wrong or missing synthetic Authorization\n{evidence}")
            assert row["max_tokens"], f"{room} #{n}: this send names no reply cap\n{evidence}"
        room_caps = {row["max_tokens"] for row in got["posts"]}
        assert len(room_caps) == 1, f"{room}: the reply cap moved inside one turn {sorted(room_caps)}\n{evidence}"
        assert room_caps == {EXPECTED_REPLY_CAP}, (
            f"{room}: the reply cap is not the fixed stock allowance {EXPECTED_REPLY_CAP}: {sorted(room_caps)}\n{evidence}")
        caps |= room_caps
    assert len(caps) == 1, f"the reply cap moved between rooms {sorted(caps)}\n{evidence}"
    return evidence


def assert_answered(result: dict, room: str, evidence: str) -> None:
    """The turn ended as an ordinary answer, not merely with an HTTP 200: its durable result is completed and holds the
    known synthetic answer, and the room's last send, the one that answer came back on, was accepted."""
    got = result["rooms"][room]
    assert terminal_class(got) == "answered", (
        f"{room}: the turn ended {terminal_class(got)!r}, not as the model's own answer\n{evidence}")
    assert got["posts"][-1]["status"] == 200, f"{room}: its last send was not the accepted one\n{evidence}"


def assert_a2_single_send(result: dict, evidence: str, why: str) -> None:
    """Only a refused first POST with an accepted retry earns the baseline's pinned failure signature."""
    posts = result["rooms"]["A2"]["posts"]  # check_wire has already established that these are its ordered own POSTs
    if len(posts) > 1:
        assert posts[0]["status"] == 400, f"A2 sent again but its first POST was not HTTP 400\n{evidence}"
        assert_answered(result, "A2", evidence)
    assert len(posts) == 1, f"A2 re-sent before settling ({why})\n{evidence}"


def _selector_selfcheck() -> None:
    """The selector and ``check_wire`` against hand-made wire bodies — no server, no network. The documented Light draft
    is left out wherever it lands and listed; a title cut short, a retry under another reply cap and a send without
    schemas are each still CHOSEN and fail their named assertion; and every other request that carries no owner message
    fails by name instead of counting as harmless: a turn-shaped one that lost the owner's message (its words survive
    only as a copy in the system view), a marker-less tool-less one that LEADS the first send, a differently capped
    marker-less retry, and a look-alike of the Light draft that is not its shape. A wrong or missing Authorization and a
    uniformly changed reply cap are still CHOSEN and fail their named assertions."""
    room, words = "A1", owner_words("enough", "A1")
    schemas = [{"type": "function", "function": {"name": "probe", "parameters": {"type": "object"}}}]
    view = {"role": "system", "content": f"memory view of the room: {words}"}  # a copy of the words, not the message

    def post(*messages, cap=EXPECTED_REPLY_CAP, tools=schemas, model=MOCK_MODEL, path=MOCK_CHAT_PATH):
        return messages, cap, tools, model, path

    def window(*posts, auth=f"Bearer {KEY_A}"):
        """The hand-made POSTs arrive in the order given, each answered 200, and are read as one window of ``room``."""
        ledger = WireLedger()
        for messages, cap, tools, model, path in posts:
            body = {"model": model, "messages": list(messages), "max_tokens": cap, **({"tools": tools} if tools else {})}
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            ledger.settle(ledger.arrive(raw, auth, path), 200)
        got = partition(ledger.window(0, ledger.settle_point(1)), room, words)
        result = {"rooms": {room: {"status": "completed", "text": ANSWER, "window": len(posts), "posts": got["owner"],
                                   "light": got["light"], "unowned": got["unowned"]}},
                  "threshold": THRESHOLD["enough"], "posts_total": len(posts)}
        return result, got

    own = post(view, {"role": "user", "content": words})
    draft = post({"role": "user", "content": LIGHT_DRAFT_OPENINGS[0] + "\n[row:1] " + words}, cap=16_384, tools=None)
    for order in ((own, draft), (draft, own)):  # a turn's late phase can reach its window before or after its own send
        result, got = window(*order)
        assert [len(got[kind]) for kind in ("owner", "light", "unowned")] == [1, 1, 0], "the draft is left out, the turn kept"
        assert "light=1" in check_wire(result), "the draft is listed in the evidence"
    for label, wrong, expect in (
            ("title cut short", post(view, {"role": "user", "content": words[:len(room_marker(room)) + 60]}), "whole words"),
            ("retry under another cap", post(view, {"role": "user", "content": words}, cap=32_768), "reply cap moved"),
            ("send without schemas", post(view, {"role": "user", "content": words}, tools=None), "no tool schemas"),
            ("other resolved model", post(view, {"role": "user", "content": words}, model="wrong-model"),
             "wrong HTTP endpoint or resolved model"),
            ("other HTTP endpoint", post(view, {"role": "user", "content": words}, path="/v1/responses"),
             "wrong HTTP endpoint or resolved model"),
            ("owner message lost, copy kept", post(view, {"role": "user", "content": "(empty message)"}),
             "carry no owner message")):
        result, got = window(own, wrong)
        assert len(got["owner"]) + len(got["unowned"]) == 2 and not got["light"], f"{label}: a request was dropped"
        with pytest.raises(AssertionError, match=expect):
            check_wire(result)
    for label, auth in (("wrong transport key", "Bearer synthetic-wrong-key-3896"),
                        ("missing transport key", "")):
        result, got = window(own, auth=auth)
        assert len(got["owner"]) == 1 and not got["unowned"] and not got["light"], f"{label}: the send was not chosen"
        with pytest.raises(AssertionError, match="wrong or missing synthetic Authorization"):
            check_wire(result)
    result, got = window(post(view, {"role": "user", "content": words}, cap=EXPECTED_REPLY_CAP - 1))
    assert len(got["owner"]) == 1 and not got["unowned"] and not got["light"], "uniformly changed cap: the send was not chosen"
    with pytest.raises(AssertionError, match="fixed stock allowance"):
        check_wire(result)
    look = LIGHT_DRAFT_OPENINGS[0] + "\n[row:1] other rows"  # the opening alone: no owner marker anywhere in it
    for label, order in (
            ("a marker-less tool-less request leads the first send",
             (post({"role": "user", "content": "Reply OK"}, cap=16, tools=None), own)),
            ("a differently capped marker-less retry follows it",
             (own, post({"role": "user", "content": "(empty message)"}, cap=32_768, tools=None))),
            ("a Light look-alike that carries tool schemas", (own, post({"role": "user", "content": look}, cap=16_384))),
            ("a Light look-alike beside a system message",
             (own, post(view, {"role": "user", "content": look}, cap=16_384, tools=None))),
            ("a Light look-alike that is not a lone message",
             (own, post({"role": "user", "content": look}, {"role": "user", "content": "more"}, cap=16_384, tools=None)))):
        result, got = window(*order)
        assert len(got["owner"]) == 1 and len(got["unowned"]) == 1 and not got["light"], f"{label}: not told apart"
        with pytest.raises(AssertionError, match="carry no owner message"):
            check_wire(result)


def _ledger_selfcheck() -> None:
    """The ledger, the window rules and the terminal classes against hand-made POSTs — no server, no network. Records
    keep ARRIVAL order whatever order the replies come in; a request still in flight is waited for and one that never
    settles fails by name; a window that lost a record in the middle fails as a gap; a send that arrives after its turn's
    window closed lands in the NEXT window, where nobody owns it, instead of vanishing; each terminal class is told
    apart."""

    def raw(room: str) -> bytes:
        return json.dumps({"messages": [{"role": "user", "content": f"{room_marker(room)} words"}], "max_tokens": 1}).encode()

    def result_of(room: str, rows: list[dict]) -> dict:
        got = partition(rows, room, owner_words("enough", room))
        return {"rooms": {room: {"status": "completed", "text": ANSWER, "window": len(rows), "posts": got["owner"],
                                 "light": got["light"], "unowned": got["unowned"]}},
                "threshold": THRESHOLD["enough"], "posts_total": len(rows)}

    ledger = WireLedger()
    first, second = ledger.arrive(raw("A1"), "Bearer k", "/v1"), ledger.arrive(raw("A1"), "Bearer k", "/v1")
    ledger.settle(second, 200)  # the later request is answered first
    ledger.settle(first, 400)
    rows = ledger.window(0, ledger.settle_point(1))
    assert [(row["seq"], row["status"]) for row in rows] == [(0, 400), (1, 200)], "records follow arrival, not the replies"
    slow = ledger.arrive(raw("A1"), "Bearer k", "/v1")
    timer = threading.Timer(0.05, ledger.settle, (slow, 200))
    timer.start()
    assert ledger.window(0, ledger.settle_point(5))[-1]["status"] == 200, "an in-flight POST is waited for, then read settled"
    timer.join()
    stuck = ledger.arrive(raw("A1"), "Bearer k", "/v1")
    with pytest.raises(AssertionError, match="still in flight"):
        ledger.settle_point(0.05)
    with pytest.raises(AssertionError, match="not settled"):
        ledger.window(0, ledger.count())
    ledger.settle(stuck, 200)
    kept = [row for row in ledger.window(0, ledger.count()) if row["seq"] != 1]  # a record gone from the middle
    with pytest.raises(AssertionError, match="gap-free"):
        check_wire(result_of("A1", kept))
    later = WireLedger()  # A1's own second send arrives after A1's window closed at one record
    for room in ("A1", "A1", "B1"):
        later.settle(later.arrive(raw(room), "Bearer k", "/v1"), 200)
    with pytest.raises(AssertionError, match="carry no owner message"):
        check_wire(result_of("B1", later.window(1, 3)))
    for status, text, expect in (("completed", ANSWER, "answered"), ("completed", "ok", "completed-without-answer"),
                                 ("failed", "context overflow", "failed"), ("failed", ANSWER, "failed-with-answer"),
                                 ("cancelled", "", "cancelled")):
        assert terminal_class({"status": status, "text": text}) == expect, (status, expect)
    for status, last, expect in (("failed", 400, "not as the model's own answer"), ("completed", 400, "not the accepted one")):
        with pytest.raises(AssertionError, match=expect):
            assert_answered({"rooms": {"A2": {"status": status, "text": ANSWER if status == "completed" else "",
                                              "posts": [{"status": last}]}}}, "A2", "")


def cold_walk_and_control(result: dict) -> None:
    """True on every tree, and only about LEGACY recovery: A1 meets the refusal with nothing learned, B1 is an
    unaffected control on another key of the same runtime, the upstream HTTP really decided, and nothing mandatory
    was given up or bought with a shorter answer. Nothing here asks the post-refusal emergency walk to keep the
    authored tellings: this stand measures it giving all 20 up on both trees (see the module docstring)."""
    a1, a2, b1 = (result["rooms"][room]["posts"] for room in ("A1", "A2", "B1"))
    evidence = check_wire(result)  # owner's whole words, schemas and one reply cap on EVERY send of every room
    for room, posts, key in (("A1", a1, KEY_A), ("A2", a2, KEY_A), ("B1", b1, KEY_B)):
        got = result["rooms"][room]
        assert got["status"] == "completed" and ANSWER in got["text"], f"{room}: no usable answer\n{evidence}"
        assert all(row["auth"] == f"Bearer {key}" for row in posts), f"{room}: wrong transport key\n{evidence}"
        assert all(row["bible"] for row in posts), f"{room}: mandatory text lost\n{evidence}"
        # The upstream really decided: the 400 is the model's own answer to a request at or over the line, the 200 its
        # answer to one under it, so a pass cannot come from a skipped send.
        for row in posts:
            over = row["n_prompt"] >= result["threshold"]
            assert row["status"] == (400 if over else 200), f"{room}: HTTP does not follow the line\n{evidence}"
            # The pricing claim, checked against this run rather than asserted from a comment: a line that sits on
            # top of a form this stand produces is a fixture defect, and it must say so on both trees.
            assert abs(row["n_prompt"] - result["threshold"]) >= CLEARANCE, (
                f"{room}: a turn's request sits within {CLEARANCE} of the line {result['threshold']}; "
                f"the threshold must move with the measured forms\n{evidence}")
    # A1: the very first full Max request of the route is refused, then the walk is accepted in the named form.
    assert a1[0]["status"] == 400 and a1[0]["map_whole"] and not a1[0]["map_parts"], evidence
    assert a1[-1]["status"] == 200 and a1[-1]["n_prompt"] < a1[0]["n_prompt"], evidence
    assert a1[-1]["map_whole"] and not a1[-1]["map_parts"], evidence
    # Recovery steps memory and the Body Map, never a tool: every send of a room carries its first send's schemas.
    for room, posts in (("A1", a1), ("B1", b1)):
        assert {row["tools"] for row in posts} == {posts[0]["tools"]}, f"{room}: a recovery send lost a tool\n{evidence}"
    # B1: another account has taught the route nothing: it sends the same class of first request as A1's, then walks.
    assert b1[0]["status"] == 400 and b1[0]["map_whole"] and not b1[0]["map_parts"], f"B1 changed class\n{evidence}"
    assert b1[0]["bodies"] == a1[0]["bodies"] == STORY_ROOMS, f"B1's first send was already folded\n{evidence}"
    assert a1[0]["raw_bytes"] <= b1[0]["raw_bytes"] < 1.1 * a1[0]["raw_bytes"], f"B1's first send is no full Max form\n{evidence}"
    assert b1[-1]["status"] == 200, evidence
    assert result["base_url"].startswith("http://127.0.0.1:"), evidence
    # The refused first send really carried the whole carrier (every room's body, and with it its lead); and the
    # accepted rung is the memory's own smaller form (the Body Map still whole), so a body has to have actually left.
    # What the recovery send leaves of the tellings is deliberately not claimed here: that is the hinted first send's
    # promise.
    assert a1[0]["leads"] == a1[0]["bodies"] == STORY_ROOMS, f"A1's refused first send does not carry the whole carrier\n{evidence}"
    for room, posts in (("A1", a1), ("B1", b1)):
        assert posts[-1]["bodies"] < STORY_ROOMS, f"{room}: no story body left the accepted send\n{evidence}"


def test_enough_cold_walk_and_control(scenario):
    """E, any tree: the smaller memory form (the Body Map whole) is the first accepted rung of A1 and B1."""
    cold_walk_and_control(scenario("enough"))


def test_enough_candidate_a2_first_send_is_the_smaller_max_form(scenario):
    """Candidate, E: A2's first POST is the memory's ordinary telling, accepted at once, the Body Map still whole."""
    result = scenario("enough")
    a1, a2 = result["rooms"]["A1"]["posts"], result["rooms"]["A2"]["posts"]
    evidence = check_wire(result)
    assert_a2_single_send(result, evidence, "the route hint did not shape its first send")
    # A2 is asked here with words as long as A1's: nothing it was told makes its send smaller, only the form the
    # refusal taught the route to start with.
    assert len(owner_words("enough", "A2")) >= len(owner_words("enough", "A1")), (
        f"A2's words must not be the shorter ones in E\n{evidence}")
    first = a2[0]
    assert first["status"] == 200 and first["n_prompt"] <= result["threshold"] - CLEARANCE, (
        f"A2's first send was not admitted with measured room\n{evidence}")
    assert first["raw_bytes"] < a1[0]["raw_bytes"], evidence
    assert a1[0]["bodies"] == a1[0]["leads"] == STORY_ROOMS, f"A1's refused first is not the whole carrier\n{evidence}"
    assert first["bodies"] < a1[0]["bodies"], f"the memory's long bodies are still in A2's first send\n{evidence}"
    assert first["leads"] == STORY_ROOMS, f"A2's first send fell below the authored leads\n{evidence}"
    assert first["map_whole"] and not first["map_parts"], f"the Body Map stepped down though the memory form sufficed\n{evidence}"
    assert first["bible"] and first["owner_words"] and first["tools"] == a1[0]["tools"], evidence
    assert_answered(result, "A2", evidence)  # and that one accepted send ended the turn as an ordinary answer


def test_below_every_legal_form_nothing_mandatory_is_dropped_or_refused_unsent(scenario):
    """Negative control, any tree: with no legal form under the line the BIBLE line, the owner's words and the Body Map
    (whole, or at its parts) are never given up to look smaller, and one earlier refusal never makes the next chat skip
    the send.

    A1 walks the whole ladder (the whole carrier, the smaller Max form, the books rung's Body Map at its parts) and every
    step is refused. A2 and B1 may
    start lower on a tree that learned something, but each of them really sends at least one request over HTTP, keeps
    its mandatory text in every request, keeps the authored tellings in its first send and never goes under A1's
    smallest legal form (the Body Map at its parts)."""
    result = scenario("none")
    a1, a2, b1 = (result["rooms"][room]["posts"] for room in ("A1", "A2", "B1"))
    evidence = check_wire(result)  # N and A3 included: whole words, schemas and one reply cap on every refused send too
    assert len(a1) >= 3 and a1[-1]["map_parts"] and not a1[-1]["map_whole"], f"A1 did not reach the books rung\n{evidence}"
    smallest = min(row["n_prompt"] for row in a1)
    for room, posts in (("A1", a1), ("A2", a2), ("B1", b1)):
        assert posts, f"{room}: a refusal elsewhere made this chat send nothing\n{evidence}"
        assert all(row["status"] == 400 and row["n_prompt"] >= result["threshold"] for row in posts), evidence
        assert all(row["n_prompt"] - result["threshold"] >= CLEARANCE for row in posts), (
            f"{room}: a turn's send sits within {CLEARANCE} of the irreducible line\n{evidence}")
        assert all(row["bible"] and row["owner_words"] and row["tools"] for row in posts), f"{room}: mandatory text lost\n{evidence}"
        assert min(row["n_prompt"] for row in posts) >= smallest - 15_000, f"{room}: under the smallest legal form\n{evidence}"
        assert all(row["map_whole"] or row["map_parts"] for row in posts), f"{room}: the Body Map left the request\n{evidence}"
        # The hinted first send keeps what a telling is owed, before any retry: the promise the route makes about the
        # NEXT chat is not allowed to buy its size by dropping the authored leads.
        assert posts[0]["leads"] == STORY_ROOMS, f"{room}: its FIRST send fell below the authored leads\n{evidence}"
    # No request was ever admitted, so no room ends as the model's answer: the durable terminal of a size refusal that no
    # recovery undid is the host's failed one. Nothing here asks which recovery stages a tree walked to get there.
    for room in ("A1", "A2", "B1"):
        assert terminal_class(result["rooms"][room]) == "failed", (
            f"{room}: the turn ended {terminal_class(result['rooms'][room])!r}, not failed\n{evidence}")


def test_none_a3_after_the_line_recovers_does_not_inflate_its_first_send(scenario):
    """Every tree: after every legal form was refused at N's line, stage R puts the account back on key A and raises
    the line to what this account's own route last sent, plus the measured spread between two new chats' first sends.
    A fresh chat must then be admitted by that FIRST send, and must not hand back the long story bodies it did not
    need at that rung: a route that re-inflates a new chat's first send after its own smaller send was refused is
    refused again by the same HTTP path, which is the failure this stage exists to catch.

    Nothing is written beforehand, the line comes from this run's own refusals, and B1's evidence is taken before it
    moves — the control's own first send is still the whole-books class refused at N's line."""
    result = scenario("none")
    evidence = check_wire(result)
    a2 = result["rooms"]["A2"]["posts"]
    a3 = result["rooms"]["A3"]["posts"]
    assert result["recovered_line"] > result["threshold"], f"stage R never moved the line\n{evidence}"
    assert a3, f"A3: the recovery stage sent nothing\n{evidence}"
    assert a2, f"A2 sent nothing, so stage R has no reference to read\n{evidence}"
    # The account really came back: a stage whose line is read from key A is worthless if the send still rides key B.
    assert all(row["auth"] == f"Bearer {KEY_A}" for row in a3), f"A3 did not run on the restored key A\n{evidence}"
    # The bound is the size THIS account's own route last put on the wire: A2's first send, refused at N's line. Not
    # a rung A1's emergency walk happened to reach — the two are different claims about different things.
    last_sent = a2[0]["n_prompt"]
    assert result["refused_before_recovery"] == last_sent, (
        f"stage R's line is not read from the send it follows\n{evidence}")
    first = a3[0]
    assert first["n_prompt"] <= last_sent + RECOVERY_SPREAD, (
        f"A3's first send re-inflated past the {last_sent} mock tokens this account's route itself just sent\n{evidence}")
    assert first["status"] == 200, f"A3's first send was refused again by the recovered line\n{evidence}"
    assert len(a3) == 1, f"A3 walked instead of starting where the refusal taught it\n{evidence}"
    assert first["bodies"] <= a2[0]["bodies"], (
        f"A3's first send carries more whole story bodies than the send this account's route itself just made "
        f"({a2[0]['bodies']} of {STORY_ROOMS} rooms still whole)\n{evidence}")
    assert first["leads"] == STORY_ROOMS, f"A3's first send fell below the authored leads\n{evidence}"
    assert first["bible"] and first["owner_words"] and first["tools"], evidence
    assert_answered(result, "A3", evidence)  # the admitted chat ended as an ordinary answer, not only with an HTTP 200
    # The control is still the control: another key of the same runtime was refused its own whole-books first send at
    # N's line, before stage R moved anything.
    b1 = result["rooms"]["B1"]["posts"]
    assert b1[0]["status"] == 400 and b1[0]["map_whole"] and not b1[0]["map_parts"], f"B1's control changed\n{evidence}"
    assert all(row["auth"] == f"Bearer {KEY_B}" for row in b1), f"B1's evidence was not all taken on key B\n{evidence}"
