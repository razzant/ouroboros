"""Python 3.10 gets python-multipart 0.0.35's parsing fixes (``ouroboros/multipart_backport.py``).

Every test but two expects upstream's own reading (0.0.37) of ordinary forms and headers, so it holds on any
installation. Only enabling differs, and it follows the python-multipart that is loaded: 0.0.32 alone is patched,
and only for it is the backport imported. Only where 0.0.32 is loaded do two tests run: one observes that the
parsers take the backport's separator skip and boundary search, the other (differential) runs the backport's
writers beside a pristine copy of 0.0.32's own in every chunking. ``tests/test_python_runtime_pin.py``
holds what each Python line installs and ``tests/test_starlette_backport.py`` Starlette's own fixes. The fixtures
are tiny benign forms.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import pathlib
import sys
import types

import pytest
import python_multipart
import starlette
from python_multipart.exceptions import MultipartParseError, QuerystringParseError
from python_multipart.multipart import FLAG_PART_BOUNDARY
from starlette.applications import Starlette
from starlette.datastructures import Headers, UploadFile
from starlette.formparsers import FormParser, MultiPartParser
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

import ouroboros
from ouroboros import starlette_backport
from tests._starlette_forms import _BOUNDARY, _FORM, _form, backport_bindings

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

REPO = pathlib.Path(__file__).resolve().parents[1]
OLD_MULTIPART = python_multipart.__version__ == starlette_backport._MULTIPART_VERSION  # what this process loaded
# Lines like the delimiter inside a value: a longer word after it, a hyphen and a word, a CR without its LF.
_LIKE_VALUE = b"one\r\n--ouroboros-formal\r\n--ouroboros-form-notes\r\n--ouroboros-form\rend"
_LIKE = _form(("notes", None, _LIKE_VALUE))
_RUN = b"a=1&&b=2&"
_MULTIPART = f"multipart/form-data; boundary={_BOUNDARY}"


@pytest.fixture
def enabled(monkeypatch):
    """This process as ``server.py`` leaves it; every name the backports rebind is restored after the test."""
    for owner, name in backport_bindings():
        monkeypatch.setattr(owner, name, getattr(owner, name))
    starlette_backport.enable()


@pytest.mark.parametrize(("version", "patches"), [("0.0.32", True), ("0.0.37", False)])
def test_only_python_multipart_0_0_32_is_patched_and_only_for_it_is_the_backport_imported(monkeypatch, version,
                                                                                           patches):
    bindings = backport_bindings()[2:]  # python-multipart's own; Starlette's two are tests/test_starlette_backport.py
    for owner, name in bindings:
        monkeypatch.setattr(owner, name, getattr(owner, name))
    monkeypatch.setattr(python_multipart, "__version__", version)
    monkeypatch.setattr(starlette, "__version__", "1.11.2")
    monkeypatch.delitem(sys.modules, "ouroboros.multipart_backport", raising=False)
    monkeypatch.delattr(ouroboros, "multipart_backport", raising=False)
    before = [getattr(owner, name) for owner, name in bindings]
    assert starlette_backport.enable() is False  # Starlette 1.11.2 has its own fixes
    after = [getattr(owner, name) for owner, name in bindings]
    assert starlette_backport.enable() is False and [getattr(owner, name) for owner, name in bindings] == after
    backport = sys.modules.get("ouroboros.multipart_backport")
    if patches:
        assert after == [backport._querystring_write, backport._multipart_write, *[backport.parse_options_header] * 3]
    else:
        assert backport is None and after == before
        from ouroboros import multipart_backport  # called directly, it keeps its own guard

        assert multipart_backport.enable() is False and [getattr(owner, name) for owner, name in bindings] == before


async def _readings(parser_class, content_type: str, body: bytes) -> list[list[tuple[str, str]]]:
    """What ``parser_class`` reads from ``body`` sent in chunks of each size from one byte to the whole body."""
    readings = []
    for size in range(1, len(body) + 1):
        async def stream(size=size):
            for start in range(0, len(body), size):
                yield body[start:start + size]
            yield b""  # as a request's stream ends

        form = await parser_class(Headers({"content-type": content_type}), stream()).parse()
        reading = []
        for key, value in form.multi_items():
            if isinstance(value, UploadFile):
                value = f"{value.filename}: {(await value.read()).decode()}"
            reading.append((key, value))
        await form.close()
        readings.append(reading)
    return readings


@pytest.mark.parametrize(("parser", "content_type", "body", "read"), [
    (MultiPartParser, _MULTIPART, _FORM, [("поле", "значение ężć"), ("doc", "файл.txt: %PDF-1.4"), ("lone", "é")]),
    (MultiPartParser, _MULTIPART, _LIKE, [("notes", _LIKE_VALUE.decode())]),  # each candidate the search passes
    (FormParser, "application/x-www-form-urlencoded", _RUN, [("a", "1"), ("b", "2")]),  # a separator run, skipped
])
def test_ordinary_forms_read_the_same_in_any_chunking(enabled, parser, content_type, body, read):
    assert asyncio.run(_readings(parser, content_type, body)) == [read] * len(body)


async def _echo(request):
    async with request.form() as form:
        return JSONResponse({key: getattr(value, "filename", value) for key, value in form.multi_items()})


def test_a_form_reads_whatever_the_case_of_its_media_type_and_keeps_quoted_parameters(enabled):
    """A media type is case-insensitive and a quoted filename keeps its ``;`` and escaped quotes. Both are read by
    the ``parse_options_header`` that Starlette's ``requests`` and ``formparsers`` imported by name."""
    body = _form(("doc", 'notes; draft \\"two\\".txt', b"text"), ("поле", None, b"value"))
    with TestClient(Starlette(routes=[Route("/form", _echo, methods=["POST"])])) as client:
        answer = client.post("/form", content=body,
                             headers={"content-type": f"Multipart/Form-Data; boundary={_BOUNDARY}"})
    assert (answer.status_code, answer.json()) == (200, {"doc": 'notes; draft "two".txt', "поле": "value"})


def test_header_parameters_split_outside_quotes_and_keep_a_quoted_backslash(enabled):
    """Two ordinary parameters read as two when the first quoted value ends in an escaped backslash (``dir\\``): the
    ``;`` split honours the escape, so that value cannot swallow ``name``. A quoted ``;`` and escaped quotes stay."""
    for parser in (python_multipart.multipart.parse_options_header,
                   starlette.formparsers.parse_options_header, starlette.requests.parse_options_header):
        assert parser('form-data; filename="dir\\\\"; name="field"') == (
            b"form-data", {b"filename": b"dir\\", b"name": b"field"})
        assert parser('form-data; name="a;b \\"q\\""; filename="x.txt"') == (
            b"form-data", {b"name": b'a;b "q"', b"filename": b"x.txt"})


@pytest.mark.skipif(not OLD_MULTIPART, reason="the backport patches python-multipart 0.0.32 alone")
def test_ordinary_forms_take_the_one_step_separator_skip_and_the_one_search_to_the_closing_boundary(enabled,
                                                                                                    monkeypatch):
    """Observed through the public parsers, calling through to the backport's own operations: a run of ``&`` is
    passed by one ``_AMPERSAND_RUN_RE.match``, and ``_delimiter_at`` runs once from the start of a part's data and
    returns where the real closing boundary starts, past the three look-alikes inside ``_LIKE_VALUE``."""
    from ouroboros import multipart_backport

    pattern, search = multipart_backport._AMPERSAND_RUN_RE, multipart_backport._delimiter_at
    skips, searches = [], []

    class Skip:
        @staticmethod
        def match(data, pos, endpos):
            found = pattern.match(data, pos, endpos)
            skips.append((pos, found.end() if found else None))
            return found

    def delimiter_at(self, data, start, length):
        found = search(self, data, start, length)
        searches.append((start, found, length))
        return found

    monkeypatch.setattr(multipart_backport, "_AMPERSAND_RUN_RE", Skip)
    monkeypatch.setattr(multipart_backport, "_delimiter_at", delimiter_at)

    querystring = python_multipart.multipart.QuerystringParser(callbacks={})
    querystring.write(_RUN)
    querystring.finalize()
    assert skips == [(4, 5), (9, None)]  # ``a=1&&b=2&``: from index 4, one match passes the second ``&``; then the end

    multipart = python_multipart.multipart.MultipartParser(_BOUNDARY, callbacks={})
    multipart.write(_LIKE)
    multipart.finalize()
    value_start = _LIKE.index(_LIKE_VALUE)
    assert searches == [(value_start, value_start + len(_LIKE_VALUE), len(_LIKE))]


def _pristine():
    """An unpatched copy of the loaded ``python_multipart.multipart``, sharing its exceptions."""
    spec = importlib.util.find_spec("python_multipart.multipart")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_EVENTS = ("part_begin", "part_data", "part_end", "header_begin", "header_field", "header_value", "header_end",
           "headers_finished", "field_start", "field_name", "field_data", "field_end", "end")
# Each case's parsers (class, arguments), the body they read and whether 0.0.32 refuses it.
_DIFFERENTIAL = {
    "form": [  # an ordinary form, and one whose boundary its body does not use: 0.0.32's error at its offset
        ("MultipartParser", {"boundary": _BOUNDARY}, _FORM, False),
        ("MultipartParser", {"boundary": _BOUNDARY + "s"}, _FORM, True),
    ],
    "text like a delimiter": [("MultipartParser", {"boundary": _BOUNDARY}, _LIKE, False)],
    "separator run": [  # skipped, or refused at its second separator when strict
        ("QuerystringParser", {}, _RUN, False), ("QuerystringParser", {"strict_parsing": True}, _RUN, True),
    ],
}


def _run(parser_class, arguments: dict, chunks: list[bytes], writer=None) -> tuple:
    """Every callback with its bytes, each write's answer, the error that ended the run and the parser's state."""
    events, answers, error = [], [], None

    def note(name):
        return lambda *span: events.append((name, bytes(span[0][span[1]:span[2]])) if span else (name,))

    parser = parser_class(callbacks={f"on_{name}": note(name) for name in _EVENTS}, **arguments)
    if writer is not None:
        parser._internal_write = types.MethodType(writer, parser)
    try:
        for chunk in chunks:
            answers.append(parser.write(chunk))
        parser.finalize()
    except (MultipartParseError, QuerystringParseError) as exc:
        error = (type(exc), str(exc), exc.offset)
    state = {key: value for key, value in vars(parser).items() if key not in ("callbacks", "_internal_write")}
    if "flags" in state:  # a candidate 0.0.32 gave up can leave its last-boundary bit, read only after the other
        state["flags"] &= FLAG_PART_BOUNDARY
    return events, answers, error, state


@pytest.mark.skipif(not OLD_MULTIPART, reason="the backport patches python-multipart 0.0.32 alone")
@pytest.mark.parametrize("case", list(_DIFFERENTIAL))
def test_the_backport_writes_as_pristine_0_0_32_does_in_every_chunking(case):
    from ouroboros import multipart_backport

    pristine = _pristine()
    writers = {"MultipartParser": multipart_backport._multipart_write,
               "QuerystringParser": multipart_backport._querystring_write}
    for kind, arguments, body, refused in _DIFFERENTIAL[case]:
        parser_class = getattr(pristine, kind)
        for size in range(1, len(body) + 1):
            chunks = [body[start:start + size] for start in range(0, len(body), size)]
            own = _run(parser_class, arguments, chunks)
            assert (own[2] is not None) is refused, (case, arguments, size, own[2])
            assert _run(parser_class, arguments, chunks, writers[kind]) == own, (case, kind, arguments, size)


def test_python_multipart_license_and_notice_ship_with_the_backport():
    """The backport is derived from Apache-2.0 code: upstream's exact License text travels with it in the wheel,
    and upstream's copyright notice heads the module."""
    package = REPO / "ouroboros"
    digest = hashlib.sha256((package / "python-multipart-LICENSE").read_bytes()).hexdigest()
    assert digest == "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
    setuptools = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]
    assert "python-multipart-LICENSE" in setuptools["package-data"]["ouroboros"]
    assert (package / "multipart_backport.py").read_text(encoding="utf-8").startswith(
        "# Copyright 2012, Andrew Dunham\n")
