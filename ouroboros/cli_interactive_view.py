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
from dataclasses import dataclass
from textwrap import fill
from typing import TYPE_CHECKING, Any, Callable, Iterator

from ouroboros import cli_interactive_wire as wire
from ouroboros.attachment_access_rows import lines as access_lines

if TYPE_CHECKING:
    from prompt_toolkit.document import Document
    from prompt_toolkit.output import Output

RestoreDraft = Callable[[str, tuple | None], bool]
PromptContext = tuple[tuple[str, str], ...]  # Plain text and its existing transcript tone.
PromptUpdate = Callable[[], tuple[str, PromptContext, tuple] | None]

_UNSAFE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028-\u202e\u2066-\u2069\ud800-\udfff]")
# The terminal sets its own background. Use its readable foreground for System text on either theme.
_STYLES = {"owner": "1;34", "mind": "1;38;5;168", "system": "1", "strong": "1", "accent": "38;5;161"}
MEDIA_DELIVERY = ("PDF, audio and video go to this room’s model as they are when it takes that format, "
                  "with /reply to the task’s model. Otherwise the model gets a file reference.")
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


def question_lines(quiz: dict, origin: str, *, hint: bool = True, current: dict | None = None,
                   show_form: bool = True) -> Iterator[tuple[str, str]]:
    """Keep the selected form separate from a newer observation of its lifecycle."""
    if project := quiz.get("project_name"):
        yield f"From Project {one(project)}", "strong"
    if source := _presence_source_line(quiz):
        yield source, "strong"
    if quiz.get("choice_identity"):
        yield f"Question reference: {one(quiz['choice_identity'])}", ""
    if quiz.get("secret_request"):
        return
    yield str(quiz.get("question") or "Question"), ""
    if show_form:
        if quiz.get("stake"):
            yield f"At stake: {quiz['stake']}", ""
        for ix, option in enumerate(wire.option_rows(quiz), 1):
            detail = f" — {one(option['detail'])}" if option.get("detail") else ""
            recommended = " (recommended)" if option.get("recommended") else ""
            yield f"  {ix}. {one(option.get('label'))}{detail}{recommended}", ""
        for item in wire.rows(quiz.get("materials")):
            yield "  " + file_line(item, "Question material", origin), ""
        if quiz.get("host_facts"):
            yield f"Host facts: {quiz['host_facts']}", ""
    outcome = quiz if current is None else current
    state = outcome.get("state", "open")
    if state in wire.ANSWERABLE:
        if show_form and state == "expired_terminal":
            yield "The asking task finished. You can still answer the original question.", ""
        if show_form and quiz.get("assumption"):
            yield f"Without an answer: {one(quiz['assumption'])}", ""
        if show_form and hint:
            yield "/answer: pick an option or type a reply.", ""
    else:
        label = {"answered": "Answer recorded", "closed": "Question closed",
                 "superseded": "Question was replaced"}.get(state, "Question status unavailable")
        yield answer_record(outcome, label, confirmed=current is not None), ""


def _presence_source_line(row: dict) -> str:
    if source := presence_source(row):
        url = source.get("url")
        link = f" · {one(url)}" if isinstance(url, str) and url.startswith(("https://", "http://")) else ""
        return f"Private Presence source: {one(source.get('label') or 'Place')}{link}"
    return ""


@dataclass
class _Question:
    result: asyncio.Future[str | None]
    draft: Document
    prompt: str
    context: PromptContext
    update: PromptUpdate | None
    target: tuple | None  # None for a menu; () for a question that no longer shows a fresh answer form.
    drawn: tuple[str, PromptContext, tuple | None] | None = None

    @property
    def presentation(self) -> tuple[str, PromptContext, tuple | None]:
        return self.prompt, self.context, self.target


class Terminal:
    _plain_output: Output | None = None

    def __init__(self, status: Callable[[int], str], submit: Callable[[str, tuple | None, RestoreDraft], None],
                 escape: Callable[[], None], done: Callable[[str, Callable[[], None] | None], bool],
                 answer_target: Callable[[], tuple]):
        from prompt_toolkit import PromptSession
        from prompt_toolkit.application import get_app_session
        from prompt_toolkit.history import DummyHistory
        from prompt_toolkit.output import DummyOutput
        from prompt_toolkit.utils import is_dumb_terminal

        self.status, self.submit, self.escape, self.done = status, submit, escape, done
        self.answer_target = answer_target
        self._shown_target: tuple = ()
        self._queued_target: tuple | None = None
        self.draft_target: tuple | None = None  # None: no draft; (): began with no exact question
        self.draft_revision = 0
        self.ending = False
        self.mark = prompt_mark(sys.stdout.encoding)
        output = get_app_session().output
        self._plain_output = output if is_dumb_terminal() else None
        self._plain_prompt: tuple[str, str, bool] | None = None
        self.color = self._plain_output is None and "NO_COLOR" not in os.environ
        self.question: _Question | None = None
        self.drafts: dict[int, tuple[Document, tuple | None]] = {}
        self.room: int | None = None
        self.lines: list[str] = []
        if self._plain_output is not None:
            self.lines.append("Simple terminal: use individual keys and Enter (CR or Ctrl+M) to submit.\r\n"
                              "Corrections print on a new line; each pasted CR can submit.\r\n"
                              "For a line-only shell, use ouroboros chat send or ouroboros run.\r\n")
        # An implicit output lets prompt_toolkit run a different Application on a dumb
        # terminal. Keep the original bindings and hooks; only its screen writes go to the sink.
        self.session = PromptSession(history=DummyHistory(), key_bindings=self._bindings(), multiline=True,
                                     prompt_continuation=lambda width, *_: " " * width, erase_when_done=True,
                                     message=self._prompt, bottom_toolbar=self._toolbar,
                                     complete_while_typing=False, enable_open_in_editor=False,
                                     output=DummyOutput() if self._plain_output is not None else output)
        # The VT parser and then the key-binding matcher both wait on a bare Esc. Allow
        # split sequences and Alt+Enter without stacking the toolkit's two default delays.
        self.session.app.ttimeoutlen = 0.10
        self.session.app.timeoutlen = 0.05
        self.session.app.before_render += self._paint_lines
        self.session.app.after_render += self._note_question_paint
        self.session.default_buffer.on_text_changed += self._track_draft

    @property
    def drawn_target(self) -> tuple:
        # The live census can disqualify a displayed form but cannot display a replacement.
        return self._shown_target if self._shown_target and self._shown_target == self.answer_target() else ()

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

    def _prompt_text(self) -> str:
        return f"{fill(self.question.prompt, self.width() - 1)}\nChoice {self.mark}" if self.question else self.mark

    def _prompt(self) -> Any:
        from prompt_toolkit.formatted_text import ANSI

        return ANSI(self._paint(self._encodable(self._prompt_text()), "accent"))

    def _toolbar(self) -> str:
        return self._encodable(self.status(self.width() - 1))

    def _bindings(self) -> Any:
        from prompt_toolkit.enums import DEFAULT_BUFFER
        from prompt_toolkit.filters import Condition, has_focus
        from prompt_toolkit.key_binding import ConditionalKeyBindings, KeyBindings

        keys = KeyBindings()
        plain = Condition(lambda: self._plain_output is not None)

        @keys.add("c-r", filter=plain)
        @keys.add("c-s", filter=plain)
        def skip_hidden_search(_event: Any) -> None:
            # The plain renderer cannot show prompt_toolkit's separate search field.
            pass

        @keys.add("enter")
        def submit(event: Any) -> None:
            buffer = event.current_buffer
            original = buffer.document
            text = original.text

            def echo() -> None:
                # A session command doesn't answer the choice. Don't redraw its form on the Panic path.
                self._queue_plain_prompt(original, submitted=True, show_context=False)

            plain_echo = echo if self._plain_output is not None else None
            # Special commands schedule Panic first, then commit the pending echo before any feedback.
            handled = self.done(text, plain_echo)
            if handled:
                if self.question is None:
                    self.draft_target = None
                buffer.reset()
                return
            if self.question is None and original.is_cursor_at_the_end and text.endswith("\\"):
                buffer.delete_before_cursor(1)
                buffer.insert_text("\n")
                return
            if (question := self._current_question()) is not None and question.drawn != question.presentation:
                self.refresh()  # Keep the input; only a later press at the shown choice can submit it.
                return
            if plain_echo is not None:
                self._queue_plain_prompt(original, submitted=True)  # Enter can share a batch with the last keys.
            if self.question is not None:
                self._end_question(text)
                return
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
            if self._plain_output is not None:
                self._close_plain_prompt()
            if not self._end_question(None):
                self.draft_target = None
                self.draft_revision += 1  # Also invalidates a pending restoration when the editor was already empty.
                event.current_buffer.reset()

        @keys.add("c-d")
        def eof(event: Any) -> None:
            if not event.current_buffer.text:
                self.done("/exit", None)
            else:
                event.current_buffer.delete()

        @keys.add("escape")
        def escape(_event: Any) -> None:
            if not self._end_question(None):
                self.escape()

        # On a rich terminal the toolkit handles its own (visible) search field.
        # Only the editor rendered by the client can send or choose an action.
        return ConditionalKeyBindings(keys, has_focus(DEFAULT_BUFFER))

    async def run(self) -> None:
        try:
            await self.session.prompt_async(handle_sigint=False)
        except EOFError:
            pass
        finally:
            self.ending = True
            if self._plain_output is not None:
                self._close_plain_prompt()
            self._flush_lines()

    def finish(self) -> None:
        self._end_question(None)
        self.ending = True
        if self.session.app.is_running:
            self.session.app.exit(result="")

    async def ask(self, question: str, *, context: PromptContext = (), update: PromptUpdate | None = None,
                  target: tuple | None = None) -> str | None:
        if self.ending:
            return None
        buffer = self.session.default_buffer
        which = asyncio.get_running_loop().create_future()
        self.question = _Question(which, buffer.document, one(question), context, update, target)
        buffer.reset()
        self.refresh()
        try:
            return await which
        finally:
            if self.question is not None and self.question.result is which:
                self._end_question(None)

    def _end_question(self, result: str | None) -> bool:
        if self.question is None:
            return False
        which, draft = self.question.result, self.question.draft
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
        self._shown_target, self._queued_target = (), None
        self.refresh()

    def say(self, text: str, tone: str = "") -> None:
        if self._plain_output is not None:
            self._close_plain_prompt()
        self.lines.append(self._line(text, tone))
        if self.session.app.is_running:
            self.refresh()
        else:
            self._flush_lines()

    def show_help(self) -> None:
        self.say(HELP)

    def _line(self, text: str, tone: str) -> str:
        return self._paint(self._encodable(safe(text)), tone) + "\r\n"

    def _current_question(self) -> _Question | None:
        question = self.question
        if question and question.update and (updated := question.update()) is not None:
            prompt, context, target = updated
            question.prompt, question.context, question.target = one(prompt), context, target
        return question

    def _queue_question_context(self, leading: str = "") -> bool:
        question = self._current_question()
        # Ordinary output still arrives immediately. Repeat only the open choice's own form
        # at the end of that batch, before the same editor, rather than on every keystroke.
        if not question or not question.context or (question.drawn == question.presentation and not self.lines):
            return False
        self._close_plain_prompt()
        if leading:
            self.lines.append(leading)
        self.lines.extend(self._line(text, tone) for text, tone in question.context)
        if question.target is not None:
            self._queued_target = question.target
        return True

    def _close_plain_prompt(self) -> None:
        if self._plain_prompt is not None:
            self.lines.append("\r\n")
            self._plain_prompt = None

    def _queue_plain_prompt(self, document: Document, *, submitted: bool = False, show_context: bool = True) -> None:
        toolbar = "" if submitted else f"{safe(self._toolbar())}\n"
        context_queued = show_context and self._queue_question_context(toolbar)
        prompt = self._prompt_text() if show_context else self.mark
        previous = self._plain_prompt
        heading = previous[0] if submitted and previous is not None else toolbar + prompt
        at_end = submitted or document.is_cursor_at_the_end
        draft = safe(document.text)
        if not at_end:
            draft += f" [cursor after {document.cursor_position} characters]"
        current = (heading, draft, at_end)
        if current != previous:
            if (previous is not None and heading == previous[0] and at_end and previous[2]
                    and draft.startswith(previous[1])):
                text = draft[len(previous[1]):]
            else:
                self._close_plain_prompt()
                # A correction needs a fresh line, not another copy of an unchanged toolbar.
                same_heading = previous is not None and heading == previous[0]
                prefix = prompt if context_queued or same_heading else heading
                text = prefix + draft
            self.lines.append(self._encodable(text))
            self._plain_prompt = current
        if submitted:
            self._close_plain_prompt()

    def _flush_lines(self) -> None:
        if self.lines:
            output = self._plain_output
            text = "".join(self.lines)
            if output is None:
                output = self.session.output
                output.enable_autowrap()
            else:
                text = text.replace("\r\n", "\n").replace("\n", "\r\n")
            output.write_raw(text)
            output.flush()
            self.lines.clear()
            if self._queued_target is not None:
                self._shown_target, self._queued_target = self._queued_target, None

    def _paint_lines(self, app: Any) -> None:
        if self._plain_output is None and not (self.ending or app.is_done):
            self._queue_question_context()
        if self._plain_output is not None:
            if self.ending or app.is_done:
                self._close_plain_prompt()
            else:
                self._queue_plain_prompt(self.session.default_buffer.document)
            self._flush_lines()
        elif self.lines:
            # This is our output, on the app's event loop. Replace the editor's old paint before
            # writing the transcript, but keep raw input attached so Enter never becomes Ctrl+J.
            app.renderer.erase()
            self._flush_lines()
            app.renderer.request_absolute_cursor_position()

    def _note_question_paint(self, app: Any) -> None:
        # The transcript/plain prompt has flushed in before_render, and the rich prompt in render.
        if self.question is not None and not (self.ending or app.is_done):
            self.question.drawn = self.question.presentation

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
        authored = role not in ("user", "system")  # only an answer's words carry what its model received
        if role == "system" and row.get("system_type") == "project_completion_summary":
            answer = row.get("completion_answer")
            if isinstance(answer, str) and answer.strip():
                authored = True  # a Project's final answer mirrored into Main; a status-only row stays quiet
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
        for line in access_lines(row.get("attachment_access"), include_whole=True) if authored else ():
            self.say(line, "system")  # what the answer's model received of the owner's files, under its words
        self.show_presence_source(row)
        if isinstance(limitation, str) and limitation.strip():
            self.say(f"System: {limitation}", "system")
        return True

    def show_presence_source(self, row: dict) -> None:
        if source := _presence_source_line(row):
            self.say(source, "strong")

    def show_question(self, quiz: dict, origin: str, *, hint: bool = True) -> None:
        for text, tone in question_lines(quiz, origin, hint=hint):
            self.say(text, tone)
        if quiz.get("secret_request"):
            self.show_secret_request(quiz)

    def note_question_display(self, target: tuple, *, replace_shown: bool) -> None:
        if not replace_shown and (self._shown_target or self._queued_target):
            return
        if self.session.app.is_running:
            self._queued_target = target  # Becomes eligible only after the transcript writes.
        else:
            self._shown_target = target  # say() wrote it synchronously before this call.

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
        output = self._plain_output if self._plain_output is not None else self.session.output
        return max(2, output.get_size().columns)

    def refresh(self) -> None:
        if self.session.app.is_running:
            self.session.app.invalidate()
