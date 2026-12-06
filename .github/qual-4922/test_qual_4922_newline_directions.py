"""Qualification only (.github/workflows/qual-4922-packet.yml), never merged: both newline directions of #4922.

tests/test_reference_book_readers.py pins one direction, a CRLF candidate against the LF copy the prefix inlines. A CRLF
installation reverses it: governance_context reads chapters as bytes, so the installed copy itself may carry CRLF. Here
every LF/CRLF pairing of the candidate file and the installed copy meets both of #4922's equality decisions, the
withholding (triad_pack_exclusions) and whether the packet carries the installed text (pack_carries), on the fixture
that test already uses: the equal chapter must match in every pairing and the cut-short one in none.
"""
import pytest

from ouroboros.tools.governance_context import REVIEW_PROTOCOL_CHAPTER as CHAPTER
from ouroboros.tools.review_admission import pack_carries
from ouroboros.tools.review_file_pack import triad_pack_exclusions
from tests.test_reference_book_readers import _PROTOCOL

CUT = _PROTOCOL[: _PROTOCOL.index("### Release sync")]
PACK = {"represent_binary": False, "m0_tree": "", "staged_tree": "", "exclude_paths": set()}


@pytest.mark.parametrize("installed_newline", ["\n", "\r\n"], ids=["installed-lf", "installed-crlf"])
@pytest.mark.parametrize("candidate_newline", ["\n", "\r\n"], ids=["candidate-lf", "candidate-crlf"])
@pytest.mark.parametrize("candidate, equal", [(_PROTOCOL, True), (CUT, False)], ids=["equal", "cut-short"])
def test_both_decisions_read_text_whichever_side_holds_crlf(tmp_path, candidate, equal, candidate_newline,
                                                             installed_newline):
    (tmp_path / CHAPTER).parent.mkdir(parents=True)
    (tmp_path / CHAPTER).write_bytes(candidate.replace("\n", candidate_newline).encode("utf-8"))
    installed = _PROTOCOL.replace("\n", installed_newline)

    excluded, note = triad_pack_exclusions(tmp_path, [CHAPTER], prefix_texts={CHAPTER: installed})
    assert (CHAPTER in excluded, CHAPTER in note) == (equal, equal)

    carries = pack_carries(tmp_path, [CHAPTER], dict(PACK))
    assert carries(CHAPTER, installed) is equal
    section, omitted = carries.section()  # the entry was read whole, so a False above is the text's own answer
    assert omitted == [] and candidate in section
