"""The tiny multipart form the Starlette #3828 suites POST and expect back.

``tests/test_starlette_backport.py`` posts it directly; ``tests/test_extension_route_streaming.py``
carries the same body and expectation out of process through a route child. Names, filenames and
text values read as UTF-8 with a latin-1 fallback, whatever charset the request names; the lone
byte is not UTF-8, so the fallback shows. Plain module-level values, no pytest fixture, and the
names ``starlette_backport.enable`` may rebind, for its suites to restore."""
from __future__ import annotations

_BOUNDARY = "ouroboros-form"


def backport_bindings() -> list[tuple[object, str]]:
    """Starlette's two patched names, then python-multipart's two parser writers and its three
    ``parse_options_header`` names (``multipart_backport``)."""
    from python_multipart import multipart
    from starlette import formparsers, requests, routing

    return [(formparsers, "_user_safe_decode"), (routing, "compile_path"),
            (multipart.QuerystringParser, "_internal_write"), (multipart.MultipartParser, "_internal_write"),
            (multipart, "parse_options_header"), (formparsers, "parse_options_header"),
            (requests, "parse_options_header")]


def _form(*parts: tuple[str, str | None, bytes]) -> bytes:
    """A multipart body whose field names and filenames travel as UTF-8."""
    lines = []
    for name, filename, value in parts:
        disposition = f'form-data; name="{name}"' + (f'; filename="{filename}"' if filename is not None else "")
        lines += [f"--{_BOUNDARY}".encode(), b"Content-Disposition: " + disposition.encode(), b"", value]
    return b"\r\n".join([*lines, f"--{_BOUNDARY}--".encode(), b""])


_FORM = _form(("поле", None, "значение ężć".encode()), ("doc", "файл.txt", b"%PDF-1.4"), ("lone", None, b"\xe9"))
_READ = {"поле": "значение ężć", "doc": "файл.txt", "lone": "é"}  # the lone byte is not UTF-8: latin-1 reads it
