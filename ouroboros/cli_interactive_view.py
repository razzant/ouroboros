"""Terminal input and output for the ordinary room client.

One prompt_toolkit application stays attached to the terminal. Questions borrow its editor, not its input stream:
Escape returns to the untouched draft, and the session's own exit/emergency keys still work in a choice. The
terminal keeps its scrollback; the client neither saves typed history nor reads an integration secret.
"""
from __future__ import annotations

import asyncio
import os
import re
import sys
from textwrap import fill
from typing import TYPE_CHECKING, Any, Callable

from ouroboros import cli_interactive_wire as wire

if TYPE_CHECKING:
    from prompt_toolkit.document import Document

RestoreDraft = Callable[[str, tuple | None], bool]

_UNSAFE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028-\u202e\u2066-\u2069\ud800-\udfff]")
# The terminal sets its own background. Use its readable foreground for System text on either theme.
_STYLES = {"owner": "1;34", "mind": "1;38;5;168", "system": "1", "strong": "1", "accent": "38;5;161"}
MEDIA_DELIVERY = ("Ordinary messages share PDF, audio and video as file references. "
                  "An addressed /reply can send the original to the task’s model if it supports that format.")
ATTACH_HELP = f"Copies the file to this server immediately. {MEDIA_DELIVERY}"
HELP = f"""Enter sends, even while work runs.
Alt+Enter, Ctrl+J or final \\: new line
Esc: actions, back or cancel Reply
Ctrl+C: clear input or leave a choice
Ctrl+D on an empty input: leave

/room          Switch rooms
/history       Read earlier saved messages (/history latest restarts from the newest page)
/reply         Address current work, including paused work
/answer        Answer a question or recover a previous answer
/attach <file> {ATTACH_HELP}
/attach clear  Remove files from this draft
/again         Recover a draft, retry the original send or copy saved text to a new draft
/actions       Show this room's actions
/secret        Find the protected form
/exit          Leave without stopping work
/panic         Request emergency stop (remote: requires an open connection)"""


def safe(text: Any) -> str:
    """Display server/authored text, never issue its terminal escape sequences or bidi controls."""
    value = str("" if text is None else text).replace("\r\n", "\n")
    return _UNSAFE.sub(lambda m: f"\\x{ord(m[0]):02x}" if ord(m[0]) < 0x100 else f"\\u{ord(m[0]):04x}", value)


def one(text: Any) -> str:
    return " ".join(safe(text).split())


def clip(text: Any, width: int) -> str:
    from prompt_toolkit.utils import get_cwidth

    flat = one(text)
    if get_cwidth(flat) <= width:
        return flat
    for i, char in enumerate(flat):
        width -= get_cwidth(char)
        if width <= 0:
            return flat[:i] + "…"
    return flat


def room_toolbar(width: int, title: str, reply: str, activity: str, *facts: str) -> str:
    """Keep the recipient and actionable facts on separate lines, at terminal cell widths."""
    from prompt_toolkit.utils import get_cwidth

    separator, reply_label = " · ", " · Reply to "
    space = width - len(reply_label)
    room = clip(title, width)
    if reply and space >= 4:
        room = clip(title, space - min(get_cwidth(reply), space // 2))
        room += reply_label + clip(reply, space - get_cwidth(room))
    status = clip(activity, width)
    for word in facts:
        if word and get_cwidth(status + separator + word) <= width:
            status += separator + word
    return f"{room}\n{status}"


def prompt_mark(encoding: str | None) -> str:
    try:
        "›".encode(encoding or "ascii")
        return "› "
    except (UnicodeError, LookupError):
        return "> "


def _link(raw: Any, origin: str) -> str:
    if isinstance(raw, str) and raw:
        if raw.startswith("/") and not raw.startswith(("//", "/\\")):
            return origin + raw
        if raw.startswith(("http://", "https://")):
            return raw
    return "open in the app"


def file_line(row: dict, fallback: str, origin: str) -> str:
    name = one(row.get("display_name") or row.get("name") or row.get("filename") or fallback)
    if row.get("unavailable"):
        return f"{name}: unavailable ({one(row['unavailable'])})"
    if row.get("available") is False:
        return f"{name}: unavailable"
    return f"{name}: {_link(row.get('download_url') or row.get('url'), origin)}"


def answer_words(quiz: dict) -> str:
    options = wire.option_rows(quiz)
    ix = quiz.get("answered_index")
    parts = [one(options[ix].get("label"))] if type(ix) is int and 0 <= ix < len(options) else []
    if quiz.get("comment"):
        parts.append(str(quiz["comment"]))
    return " · ".join(parts)


def presence_source(row: dict) -> dict:
    source = wire.mapping(row.get("presence_contact"))
    task_id = row.get("task_id")
    return source if (task_id and source.get("task_id") == task_id and source.get("binding_id")
                      and source.get("source_event_id")) else {}


def answer_delivery(quiz: dict, *, confirmed: bool = False) -> str:
    delivery = wire.mapping(quiz.get("question_delivery"))
    if quiz.get("forwarded") is True:
        return "Answer forwarded to the original room."
    if delivery.get("state") == "delivered":
        return "Delivery confirmed." if confirmed else ""
    if quiz.get("state") == "closed":
        return "Closure delivery remains pending." if delivery.get("state") == "owed" else ""
    reason = delivery.get("reason_code") or quiz.get("reason_code")
    if reason == "late_answer_delivery_unknown":
        if delivery.get("dismissed") is True:
            return "Delivery to the original room is unknown. Removed from pending; nothing was resent."
        return ("Delivery to the original room is unknown. Do not resend. "
                "In the app, use Remove from pending if offered.")
    if reason == "awaiting_recipient_read":
        return "Waiting for the task to read the answer."
    if reason == "publication_address_unknown":
        return "The original room could not be confirmed; delivery is pending."
    if reason in {"hidden_chat", "a2a_chat"}:
        return "Not forwarded: the original conversation has no owner turn."
    if reason == "mailbox_write_failed":
        return "Answer delivery remains pending: the task's mailbox could not be written."
    if reason in {"quiz_history_write_failed", "quiz_history_write_pending"}:
        return "Answer delivery remains pending: its history could not be saved yet."
    if delivery.get("state") == "owed" or reason in {"late_answer_not_delivered", "quiz_delivery_failed"}:
        return "Answer delivery remains pending."
    return "Delivery not confirmed." if quiz.get("forwarded") is False else ""


def _answer_file(row: dict) -> str:
    name = one(row.get("name") or "attachment")
    reason = one(row.get("unavailable"))
    if not reason:
        return f"Answer file: {name}"
    why = {"too_large": "too large", "download_failed": "the download failed", "missing": "missing"}.get(reason, reason)
    limit = row.get("limit_bytes")
    suffix = f" (limit: {limit:,} bytes)" if type(limit) is int and limit >= 0 else ""
    return f"Answer file: {name} — not received: {why}{suffix}"


def answer_record(quiz: dict, label: str, *, confirmed: bool = False) -> str:
    words = answer_words(quiz) if quiz.get("state") == "answered" else one(quiz.get("closed_reason"))
    return "\n".join(filter(None, (
        f"{label}: {words}" if words else label,
        *(_answer_file(row) for row in wire.rows(quiz.get("attachments"))),
        answer_delivery(quiz, confirmed=confirmed),
    )))


def pick_index(text: str, limit: int) -> int | None:
    value = text.strip()
    index = int(value) if value.isascii() and value.isdecimal() and len(value) < 10 else 0
    return index - 1 if 0 < index <= limit else None


def answer_input(words: str, quiz: dict) -> dict:
    index = pick_index(words, len(wire.option_rows(quiz)))
    if index is not None:
        return {"option_index": index}
    if words.isascii() and words.isdecimal():
        raise wire.WireError("That option is not offered. To send a number as text, use /answer text: <number>.")
    return {"comment": words.removeprefix("text:").strip() if words.startswith("text:") else words}


def work_label(name: str, target: str, names: list[str]) -> str:
    return f"{name} [{one(target)}]" if names.count(name) > 1 else name


def _card_voice(row: dict) -> str:
    """A work's own words are readable without manufacturing the off-page work or its parent."""
    child = str(row.get("delegation_role") or "").strip().lower() == "subagent"
    if row.get("role") == "user" or not (child or row.get("card_row")):
        return ""
    from ouroboros.subagent_messages import is_conversation_card_content

    if not is_conversation_card_content(row, row.get("msg_type") or row.get("system_type")):
        return ""  # a delivered file or an addressed refusal stands in the conversation
    if child:
        role = one(row.get("subagent_role"))
        return f"Subagent · {role}" if role else "Subagent"
    return "Work"


class Terminal:
    def __init__(self, status: Callable[[int], str], submit: Callable[[str, tuple | None, RestoreDraft], None],
                 escape: Callable[[], None], done: Callable[[str], bool], answer_target: Callable[[], tuple]):
        from prompt_toolkit import PromptSession
        from prompt_toolkit.history import DummyHistory

        self.status, self.submit, self.escape, self.done = status, submit, escape, done
        self.answer_target = answer_target
        self.drawn_target: tuple = ()
        self.draft_target: tuple | None = None  # None: no draft; (): began with no exact question
        self.draft_revision = 0
        self.ending = False
        self.mark = prompt_mark(sys.stdout.encoding)
        self.color = "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb"
        self.question: tuple[asyncio.Future[str | None], Document, str] | None = None
        self.drafts: dict[int, tuple[Document, tuple | None]] = {}
        self.room: int | None = None
        self.lines: list[str] = []
        self.session = PromptSession(history=DummyHistory(), key_bindings=self._bindings(), multiline=True,
                                     prompt_continuation=lambda width, *_: " " * width, erase_when_done=True,
                                     message=self._prompt, bottom_toolbar=self._toolbar,
                                     complete_while_typing=False, enable_open_in_editor=False)
        # The VT parser and then the key-binding matcher both wait on a bare Esc. Allow
        # split sequences and Alt+Enter without stacking the toolkit's two default delays.
        self.session.app.ttimeoutlen = 0.10
        self.session.app.timeoutlen = 0.05
        self.session.app.before_render += self._paint_lines
        self.session.app.after_render += self._capture_target
        self.session.default_buffer.on_text_changed += self._track_draft

    def _capture_target(self, _app: Any) -> None:
        self.drawn_target = self.answer_target()

    def _track_draft(self, buffer: Any) -> None:
        if self.question is None:
            self.draft_revision += 1
            if not buffer.text:
                self.draft_target = None
            elif self.draft_target is None:
                self.draft_target = self.drawn_target

    def _paint(self, text: str, tone: str) -> str:
        return f"\x1b[{_STYLES[tone]}m{text}\x1b[0m" if self.color and tone else text

    @staticmethod
    def _encodable(text: str) -> str:
        encoding = sys.stdout.encoding or "utf-8"
        return text.encode(encoding, "backslashreplace").decode(encoding)

    def _prompt(self) -> Any:
        from prompt_toolkit.formatted_text import ANSI

        label = f"{fill(self.question[2], self.width() - 1)}\nChoice {self.mark}" if self.question else self.mark
        return ANSI(self._paint(self._encodable(label), "accent"))

    def _toolbar(self) -> str:
        return self._encodable(self.status(self.width() - 1))

    def _bindings(self) -> Any:
        from prompt_toolkit.key_binding import KeyBindings

        keys = KeyBindings()

        @keys.add("enter")
        def submit(event: Any) -> None:
            buffer = event.current_buffer
            text = buffer.text
            if self.done(text):
                if self.question is None:
                    self.draft_target = None
                buffer.reset()
                return
            if not self.question and buffer.document.is_cursor_at_the_end and text.endswith("\\"):
                buffer.delete_before_cursor(1)
                buffer.insert_text("\n")
                return
            if self.question is not None:
                self._end_question(text)
                return
            original = buffer.document
            target, self.draft_target = self.draft_target, None
            buffer.reset()
            self.submit(text, target, self.restore_slot(original))
            # Nothing typed in a borrowed editor is sent to chat. The main editor can be repopulated
            # synchronously by submit() when nothing could be sent, keeping both its words and caret.
            if buffer.text == text and text:
                buffer.document = original
                self.draft_target = target

        @keys.add("escape", "enter")
        @keys.add("c-j")
        def newline(event: Any) -> None:
            if self.question is None:
                event.current_buffer.insert_text("\n")

        @keys.add("c-c")
        def clear(event: Any) -> None:
            if not self._end_question(None):
                self.draft_target = None
                self.draft_revision += 1  # Also invalidates a pending restoration when the editor was already empty.
                event.current_buffer.reset()

        @keys.add("c-d")
        def eof(event: Any) -> None:
            if not event.current_buffer.text:
                self.done("/exit")
            else:
                event.current_buffer.delete()

        @keys.add("escape")
        def escape(_event: Any) -> None:
            if not self._end_question(None):
                self.escape()

        return keys

    async def run(self) -> None:
        try:
            await self.session.prompt_async(handle_sigint=False)
        except EOFError:
            pass
        finally:
            self.ending = True
            self._flush_lines()

    def finish(self) -> None:
        self._end_question(None)
        self.ending = True
        if self.session.app.is_running:
            self.session.app.exit(result="")

    async def ask(self, question: str) -> str | None:
        if self.ending:
            return None
        buffer = self.session.default_buffer
        which = asyncio.get_running_loop().create_future()
        self.question = (which, buffer.document, one(question))
        buffer.reset()
        self.refresh()
        try:
            return await which
        finally:
            if self.question is not None and self.question[0] is which:
                self._end_question(None)

    def _end_question(self, result: str | None) -> bool:
        if self.question is None:
            return False
        which, draft, _ = self.question
        # Bytes already queued after Esc/Enter must reach the restored editor.
        self.session.default_buffer.reset(document=draft)
        self.session.default_buffer.selection_state = draft.selection
        self.question = None
        if not which.done():
            which.set_result(result)
        self.refresh()
        return True

    def keep(self, text: str) -> None:
        self.session.default_buffer.text = text

    def restore_slot(self, original: Document | None = None) -> RestoreDraft:
        """Restore the submitted words only if no one has edited or switched this composer since."""
        room, revision = self.room, self.draft_revision

        def restore(text: str, target: tuple | None) -> bool:
            if self.room != room or self.draft_revision != revision:
                return False
            return self.restore_answer_draft(text, target, original=original)

        return restore

    def restore_answer_draft(self, text: str, target: tuple | None, *, original: Document | None = None) -> bool:
        buffer = self.session.default_buffer
        if self.question or self.ending or buffer.text:
            return False
        if original is not None and original.text == text:
            buffer.reset(document=original)
            buffer.selection_state = original.selection
        else:
            buffer.reset()
            buffer.insert_text(text)
        self.draft_target = target or ()  # A retained answer never inherits the question on today's screen.
        self.refresh()
        return True

    def has_draft(self) -> bool:
        return bool(self.session.default_buffer.text)

    def open_room(self, chat: int) -> None:
        buffer = self.session.default_buffer
        self.draft_revision += 1
        if self.room is not None:
            self.drafts[self.room] = buffer.document, self.draft_target
            draft, target = self.drafts.pop(chat, (None, None))
            buffer.reset(document=draft)
            self.draft_target = target
        # No previous room: carry the unaddressed draft into the selected room; never submit it.
        self.room = chat
        self.refresh()

    def say(self, text: str, tone: str = "") -> None:
        self.lines.append(self._paint(self._encodable(safe(text)), tone) + "\r\n")
        if self.session.app.is_running:
            self.refresh()
        else:
            self._flush_lines()

    def show_help(self) -> None:
        self.say(HELP)

    def _flush_lines(self) -> None:
        if self.lines:
            output = self.session.output
            output.enable_autowrap()
            output.write_raw("".join(self.lines))
            output.flush()
            self.lines.clear()

    def _paint_lines(self, app: Any) -> None:
        if self.lines:
            # This is our output, on the app's event loop. Replace the editor's old paint before
            # writing the transcript, but keep raw input attached so Enter never becomes Ctrl+J.
            app.renderer.erase()
            self._flush_lines()
            app.renderer.request_absolute_cursor_position()

    def show_message(self, row: dict, origin: str) -> bool:
        """Draw a saved or live message; the older-page walk needs to know whether it printed a line."""
        role, msg_type = row.get("role"), row.get("msg_type")
        tone, label = {"user": ("owner", "You"), "system": ("system", "System")}.get(role, ("mind", "Ouroboros"))
        text = wire.words(row) if not row.get("text_placeholder") else ""
        if (row.get("is_progress") and role == "system"
                and (row.get("system_type") == "host_progress" or row.get("task_incident") or row.get("notice"))):
            if text.strip():
                self.say(f"\nSystem: {text}", "system")  # wrap; the last clause can explain what the owner pays
                return True
            return False
        label = one(row.get("sender_label") or label)
        if card_voice := _card_voice(row):
            tone, label = ("system", f"{label} · {card_voice}") if role == "system" else ("strong", card_voice)
        if row.get("is_progress"):
            if text.strip() and (row.get("narration") is not False or row.get("notice")):
                heading = f"{label}: " if card_voice else ""
                self.say("  · " + clip(heading + text, self.width() - 5), tone if role == "system" or card_voice else "")
                return True
            return False

        limitation = ""
        if role == "system" and row.get("system_type") == "project_completion_summary":
            answer = row.get("completion_answer")
            if isinstance(answer, str) and answer.strip():
                project = one(row.get("target_label") or row.get("project_name"))
                tone, label, text = "mind", f"Ouroboros · {project}" if project else "Ouroboros", answer
                notice = wire.mapping(row.get("completion_notice"))
                limitation = notice.get("cause") or row.get("completion_reason")
        if msg_type == "card":
            card = wire.mapping(row.get("card"))
            text = f"{card.get('title') or 'A card'}\n{text or row.get('fallback_text') or ''}\nOpen this card in the app."
        elif msg_type in wire.ATTACHMENTS:
            text = "\n".join(filter(None, (text or str(row.get("caption") or ""), file_line(row, msg_type, origin))))
        elif msg_type == "links":
            text = "\n".join([str(row.get("title") or ""), *[f"{one(action.get('label'))}: "
                              f"{_link(action.get('url'), origin)}" for action in wire.rows(row.get("actions"))]]).strip()
        else:
            files = [file_line(item, "file", origin) for item in wire.rows(row.get("attachments"))]
            text = "\n".join(filter(None, [text, *files]))
        source = wire.mapping(row.get("reply_to"))
        if source.get("snippet"):
            text = f"Reply to {one(source.get('author_label') or 'a message')}: {one(source['snippet'])}\n{text}"
        self.say(f"\n{label}: {text}".rstrip(), tone)
        self.show_presence_source(row)
        if isinstance(limitation, str) and limitation.strip():
            self.say(f"System: {limitation}", "system")
        return True

    def show_presence_source(self, row: dict) -> None:
        if source := presence_source(row):
            url = source.get("url")
            link = f" · {one(url)}" if isinstance(url, str) and url.startswith(("https://", "http://")) else ""
            self.say(f"Private Presence source: {one(source.get('label') or 'Place')}{link}", "strong")

    def show_question(self, quiz: dict, origin: str, *, hint: bool = True) -> None:
        if project := quiz.get("project_name"):
            self.say(f"From Project {one(project)}", "strong")
        self.show_presence_source(quiz)
        if quiz.get("choice_identity"):
            self.say(f"Question reference: {one(quiz['choice_identity'])}")
        if quiz.get("secret_request"):
            self.show_secret_request(quiz)
            return
        self.say(str(quiz.get("question") or "Question"))
        if quiz.get("stake"):
            self.say(f"At stake: {quiz['stake']}")
        for ix, option in enumerate(wire.option_rows(quiz), 1):
            detail = f" — {one(option['detail'])}" if option.get("detail") else ""
            self.say(f"  {ix}. {one(option.get('label'))}{detail}" + (" (recommended)" if option.get("recommended") else ""))
        for item in wire.rows(quiz.get("materials")):
            self.say("  " + file_line(item, "Question material", origin))
        if quiz.get("host_facts"):
            self.say(f"Host facts: {quiz['host_facts']}")
        state = quiz.get("state", "open")
        if state in wire.ANSWERABLE:
            if state == "expired_terminal":
                self.say("The asking task finished. You can still answer the original question.")
            if quiz.get("assumption"):
                self.say(f"Without an answer: {one(quiz['assumption'])}")
            if hint:
                self.say("/answer: pick an option or type a reply.")
        else:
            label = {"answered": "Answer recorded", "closed": "Question closed",
                     "superseded": "Question was replaced"}.get(state, "Question status unavailable")
            self.say(answer_record(quiz, label))

    def show_secret_request(self, quiz: dict) -> None:
        skill = one(wire.mapping(quiz.get("secret_request")).get("plugin_name") or "An integration")
        state = quiz.get("state", "open")
        outcome = wire.mapping(quiz.get("secret_outcome"))
        event = outcome.get("event")
        if event in {"secret_filled", "secret_replaced"}:
            verb = "replaced" if event == "secret_replaced" else "saved"
            ending = " The asking task had already finished." if outcome.get("late") is True else ""
            self.say(f"Secret for {skill} {verb} in Settings.{ending}")
        elif event == "secret_cancelled" or state == "closed":
            ending = " An earlier save was not confirmed." if outcome.get("interrupted_save") is True else ""
            self.say(f"Secret request for {skill} was closed.{ending}")
        elif state == "answered":
            self.say(f"Secret request for {skill} was answered. Its save details are unavailable.")
        elif state in wire.ANSWERABLE:
            self.say(f"{skill} requested a secret. /secret shows where to enter it securely.")
        else:
            self.say(f"Secret request for {skill}: {one(state)}.")

    def width(self) -> int:
        return max(2, self.session.output.get_size().columns)

    def refresh(self) -> None:
        if self.session.app.is_running:
            self.session.app.invalidate()
