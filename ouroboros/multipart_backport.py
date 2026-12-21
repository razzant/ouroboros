# Copyright 2012, Andrew Dunham
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Derived from python-multipart (https://github.com/Kludex/python-multipart), maintained by Marcelo Trylesinski;
# the License's text ships beside this module as python-multipart-LICENSE.
#
# Modified by Ouroboros, December 2026: the parsers' ``_internal_write`` are python-multipart 0.0.32's, its
# multipart one split at its state groups into three functions; 0.0.35's skip of a separator run and its search
# for a delimiter candidate replace their byte-by-byte paths, and ``_parseparam`` and ``parse_options_header``
# are 0.0.35's (unchanged in 0.0.37).
"""python-multipart 0.0.32, kept for Python 3.10, with the 0.0.35 parsing fixes that apply to it.

python-multipart 0.0.35 fixes both advisories below but 0.0.37, its current release, needs Python 3.11, so
``pyproject.toml`` keeps exactly 0.0.32 on Python 3.10. :func:`enable` gives that version the upstream
behaviour and leaves any other version untouched:

- GHSA-qj86-fwff-p8c8: time spent byte by byte on boundary padding, near-delimiters and repeated separators.
  0.0.32 knows no padding after a boundary (it reads such a line as data), so two of the changes apply: a run of
  ``&`` in a urlencoded body is passed in one step, and part data searches for the next boundary that CRLF,
  ``--`` or the chunk's end follows, past the occurrences 0.0.32 matched byte by byte and then kept as data.
- GHSA-2mhv-3mch-9wvq: a header parameter is split on ``;`` outside quoted strings, where a backslash escapes
  the next character, so a quoted value can no longer end early or swallow the next parameter.

Every other line of both writers is 0.0.32's: the parser classes, ``write`` and ``finalize``, the size limits,
marks, errors and callback bytes stay as they were. Starlette bound ``parse_options_header`` by name, so its two
modules are rebound too. Each process enables this through ``starlette_backport.enable``, which imports the module
only when 0.0.32 is loaded; it retires with the ``python-multipart==0.0.32`` pin of Python 3.10.
"""

from __future__ import annotations

import re

import python_multipart
from python_multipart import multipart as _upstream
from python_multipart.exceptions import MultipartParseError, QuerystringParseError
from python_multipart.multipart import (
    AMPERSAND,
    CR,
    FLAG_LAST_BOUNDARY,
    FLAG_PART_BOUNDARY,
    HYPHEN,
    LF,
    SPACE,
    TOKEN_CHARS,
    TOKEN_CHARS_SET,
    MultipartState,
    QuerystringState,
)

from ouroboros.starlette_backport import _MULTIPART_VERSION

_AMPERSAND_RUN_RE = re.compile(rb"&+")
_HEADER_STATES = frozenset({
    MultipartState.HEADER_FIELD_START,
    MultipartState.HEADER_FIELD,
    MultipartState.HEADER_VALUE_START,
    MultipartState.HEADER_VALUE,
    MultipartState.HEADER_VALUE_ALMOST_DONE,
    MultipartState.HEADERS_ALMOST_DONE,
})
_PART_STATES = frozenset({MultipartState.PART_DATA_START, MultipartState.PART_DATA})


def _querystring_write(self, data: bytes, length: int) -> int:
    """0.0.32's ``QuerystringParser._internal_write`` with 0.0.35's single step over a run of separators."""
    state = self.state
    strict_parsing = self.strict_parsing
    found_sep = self._found_sep

    i = 0
    while i < length:
        ch = data[i]

        # Depending on our state...
        if state == QuerystringState.BEFORE_FIELD:
            # If the 'found_sep' flag is set, we've already encountered
            # and skipped a single separator.  If so, we check our strict
            # parsing flag and decide what to do.  Otherwise, we haven't
            # yet reached a separator, and thus, if we do, we need to skip
            # it as it will be the boundary between fields that's supposed
            # to be there.
            if ch == AMPERSAND:
                if found_sep and strict_parsing:
                    raise QuerystringParseError("Skipping duplicate ampersand at %d" % i, offset=i)
                found_sep = True
                if not strict_parsing:
                    match = _AMPERSAND_RUN_RE.match(data, i + 1, length)
                    if match is not None:
                        i = match.end() - 1
            else:
                # Emit a field-start event, and go to that state.  Also,
                # reset the "found_sep" flag, for the next time we get to
                # this state.
                self.callback("field_start")
                i -= 1
                state = QuerystringState.FIELD_NAME
                found_sep = False

        elif state == QuerystringState.FIELD_NAME:
            # Try and find a separator - we ensure that, if we do, we only
            # look for the equal sign before it.
            sep_pos = data.find(b"&", i, length)

            # See if we can find an equals sign in the remaining data.  If
            # so, we can immediately emit the field name and jump to the
            # data state.
            if sep_pos != -1:
                equals_pos = data.find(b"=", i, sep_pos)
            else:
                equals_pos = data.find(b"=", i, length)

            if equals_pos != -1:
                # Emit this name.
                self.callback("field_name", data, i, equals_pos)

                # Jump i to this position.  Note that it will then have 1
                # added to it below, which means the next iteration of this
                # loop will inspect the character after the equals sign.
                i = equals_pos
                state = QuerystringState.FIELD_DATA
            else:
                # No equals sign found.
                if not strict_parsing:
                    # See also comments in the QuerystringState.FIELD_DATA case below.
                    # If we found the separator, we emit the name and just
                    # end - there's no data callback at all (not even with
                    # a blank value).
                    if sep_pos != -1:
                        self.callback("field_name", data, i, sep_pos)
                        self.callback("field_end")

                        i = sep_pos - 1
                        state = QuerystringState.BEFORE_FIELD
                    else:
                        # Otherwise, no separator in this block, so the
                        # rest of this chunk must be a name.
                        self.callback("field_name", data, i, length)
                        i = length

                else:
                    # We're parsing strictly.  If we find a separator,
                    # this is an error - we require an equals sign.
                    if sep_pos != -1:
                        raise QuerystringParseError(
                            "When strict_parsing is True, we require an "
                            "equals sign in all field chunks. Did not "
                            "find one in the chunk that starts at %d" % (i,),
                            offset=i,
                        )

                    # No separator in the rest of this chunk, so it's just
                    # a field name.
                    self.callback("field_name", data, i, length)
                    i = length

        elif state == QuerystringState.FIELD_DATA:
            # Try finding an ampersand after this position.
            sep_pos = data.find(b"&", i, length)

            # If we found it, callback this bit as data and then go back
            # to expecting to find a field.
            if sep_pos != -1:
                self.callback("field_data", data, i, sep_pos)
                self.callback("field_end")

                # Note that we go to the separator, which brings us to the
                # "before field" state.  This allows us to properly emit
                # "field_start" events only when we actually have data for
                # a field of some sort.
                i = sep_pos - 1
                state = QuerystringState.BEFORE_FIELD

            # Otherwise, emit the rest as data and finish.
            else:
                self.callback("field_data", data, i, length)
                i = length

        else:  # pragma: no cover (error case)
            msg = "Reached an unknown state %d at %d" % (state, i)
            self.logger.warning(msg)
            raise QuerystringParseError(msg, offset=i)

        i += 1

    self.state = state
    self._found_sep = found_sep
    return length


def _parseparam(s: str) -> list[str]:
    # Split on `;` outside quoted-strings, where a backslash escapes the next character (RFC 9110 §5.6.4).
    segments: list[str] = []
    start = 0
    quoted = escaped = False
    for end, char in enumerate(s):
        if escaped:
            escaped = False
        elif quoted and char == "\\":
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif char == ";" and not quoted:
            segments.append(s[start:end])
            start = end + 1
    segments.append(s[start:])

    plist: list[str] = []
    for segment in segments:
        key, eq, val = segment.partition("=")
        f = key.rstrip(" \t").lower() + "=" + val.lstrip(" \t") if eq else segment
        plist.append(f.strip(" \t"))
    return plist


def parse_options_header(value: str | bytes | None) -> tuple[bytes, dict[bytes, bytes]]:
    """Parses a Content-Type header into a value in the following format: (content_type, {parameters})."""
    if not value:
        return (b"", {})

    # If we are passed bytes, we assume that it conforms to WSGI, encoding in latin-1.
    if isinstance(value, bytes):  # pragma: no cover
        value = value.decode("latin-1")

    # For types
    assert isinstance(value, str), "Value should be a string by now"

    # If we have no options, return the string as-is.
    if ";" not in value:
        return (value.lower().strip(" \t").encode("latin-1"), {})

    ctype, *segments = _parseparam(value)
    options: dict[bytes, bytes] = {}
    for segment in segments:
        key, _, val = segment.partition("=")
        # [RFC 7578 §4.2](https://datatracker.ietf.org/doc/html/rfc7578#section-4.2)
        # forbids the RFC 5987/2231 extended syntax (`key*=`, `key*0`, ...) in
        # multipart/form-data, so we ignore those parameters and keep the plain
        # `key` authoritative.
        if "*" in key:
            continue
        if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
            val = val[1:-1].replace("\\\\", "\\").replace('\\"', '"')
        # Work around an IE6 bug where the full file path is sent instead of
        # just the filename.
        if key == "filename" and (val[1:3] == ":\\" or val[:2] == "\\\\"):
            val = val.split("\\")[-1]
        options[key.encode("latin-1")] = val.encode("latin-1")
    return ctype.lower().encode("latin-1"), options


def _data_callback(self, data: bytes, length: int, name: str, end_i: int, remaining: bool = False) -> None:
    """0.0.32's ``data_callback`` closure of ``MultipartParser._internal_write``, over the chunk ``data[:length]``.

    The 'remaining' parameter will callback from the marked value until the end of the buffer, and reset the
    mark, instead of deleting it.  This is used at the end of the write to call our callbacks with any remaining
    data in this chunk."""
    boundary = self.boundary
    boundary_length = len(boundary)
    marked_index = self.marks.get(name)
    if marked_index is None:
        return

    # Otherwise, we call it from the mark to the current byte we're
    # processing.
    if end_i <= marked_index:
        # There is no additional data to send.
        pass
    elif marked_index >= 0:
        # We are emitting data from the local buffer.
        self.callback(name, data, marked_index, end_i)
    else:
        # Some of the data comes from a partial boundary match.
        # and requires look-behind.
        # We need to use self.flags (and not flags) because we care about
        # the state when we entered the loop.
        lookbehind_len = -marked_index
        if lookbehind_len <= boundary_length:
            self.callback(name, boundary, 0, lookbehind_len)
        elif self.flags & FLAG_PART_BOUNDARY:
            lookback = boundary + b"\r\n"
            self.callback(name, lookback, 0, lookbehind_len)
        elif self.flags & FLAG_LAST_BOUNDARY:
            lookback = boundary + b"--\r\n"
            self.callback(name, lookback, 0, lookbehind_len)
        else:  # pragma: no cover (error case)
            self.logger.warning("Look-back buffer error")

        if end_i > 0:
            self.callback(name, data, 0, end_i)
    # If we're getting remaining data, we have got all the data we
    # can be certain is not a boundary, leaving only a partial boundary match.
    if remaining:
        self.marks[name] = end_i - length
    else:
        self.marks.pop(name, None)


def _delimiter_at(self, data: bytes, start: int, length: int) -> int:
    """Where the first boundary in ``data[start:length]`` that may end the part starts, ``-1`` if none (0.0.35).

    It may when CRLF, ``--`` or the chunk's end follows it, or a lone CR or ``-`` ending the chunk. 0.0.32 walked
    each other occurrence byte by byte before keeping it as data; one search passes them. An occurrence begins with
    the boundary's CR, which a boundary from a header holds nowhere else (0.0.32's own tail search rests on that
    too), so occurrences never overlap."""
    boundary = self.boundary
    found = data.find(boundary, start, length)
    if found < 0:
        return found
    after = found + len(boundary)
    if (
        after == length
        or data.startswith((b"\r\n", b"--"), after, length)
        or (after + 1 == length and data[after] in (CR, HYPHEN))
    ):
        return found
    # 0.0.35's pattern without its padding alternative. 0.0.35 keeps it on the parser; here ``re``'s own cache keeps
    # it, so the parser holds no state 0.0.32 lacks.
    match = re.compile(re.escape(boundary) + rb"(?=\r\n|--|\r\Z|-\Z|\Z)").search(data, after, length)
    return match.start() if match is not None else -1


def _delimiters(self, data: bytes, length: int, i: int, run: list) -> int:
    """0.0.32's states around the parts: the first boundary, the closing one and the epilogue after it."""
    boundary = self.boundary
    boundary_length = len(boundary)
    state, index, flags, current_header_count, current_header_size = run
    while i < length and state not in _HEADER_STATES and state not in _PART_STATES:
        c = data[i]

        if state == MultipartState.START:
            # Skip leading newlines
            if c == CR or c == LF:
                i = data.find(b"-", i)
                if i == -1:
                    # No boundary candidate in this chunk, so ignore the content after the leading CR/LF.
                    i = length
                    break
                continue

            # index is used as in index into our boundary.  Set to 0.
            index = 0

            # Move to the next state, but decrement i so that we re-process
            # this character.
            state = MultipartState.START_BOUNDARY
            i -= 1

        elif state == MultipartState.START_BOUNDARY:
            # Check to ensure that the last 2 characters in our boundary
            # are CRLF.
            if index == boundary_length - 2:
                if c == HYPHEN:
                    # Potential empty message.
                    state = MultipartState.END_BOUNDARY
                elif c != CR:
                    # Error!
                    msg = "Did not find CR at end of boundary (%d)" % (i,)
                    self.logger.warning(msg)
                    raise MultipartParseError(msg, offset=i)

                index += 1

            elif index == boundary_length - 1:
                if c != LF:
                    msg = "Did not find LF at end of boundary (%d)" % (i,)
                    self.logger.warning(msg)
                    raise MultipartParseError(msg, offset=i)

                # The index is now used for indexing into our boundary.
                index = 0

                # Callback for the start of a part.
                self.callback("part_begin")
                current_header_count = 0
                current_header_size = 0

                # Move to the next character and state.
                state = MultipartState.HEADER_FIELD_START

            else:
                # Check to ensure our boundary matches
                if c != boundary[index + 2]:
                    msg = "Expected boundary character %r, got %r at index %d" % (boundary[index + 2], c, index + 2)
                    self.logger.warning(msg)
                    raise MultipartParseError(msg, offset=i)

                # Increment index into boundary and continue.
                index += 1

        elif state == MultipartState.END_BOUNDARY:
            if index == boundary_length - 1:
                if c != HYPHEN:
                    msg = "Did not find - at end of boundary (%d)" % (i,)
                    self.logger.warning(msg)
                    raise MultipartParseError(msg, offset=i)
                index += 1
                self.callback("end")
                state = MultipartState.END

        elif state == MultipartState.END:
            # Silently discard any epilogue data (RFC 2046 section 5.1.1 allows a CRLF and optional
            # epilogue after the closing boundary). Django and Werkzeug do the same.
            i = length
            break

        else:  # pragma: no cover (error case)
            # We got into a strange state somehow!  Just stop processing.
            msg = "Reached an unknown state %d at %d" % (state, i)
            self.logger.warning(msg)
            raise MultipartParseError(msg, offset=i)

        # Move to the next byte.
        i += 1

    run[:] = state, index, flags, current_header_count, current_header_size
    return i


def _headers(self, data: bytes, length: int, i: int, run: list) -> int:
    """0.0.32's header states of a part, from its first header field to the blank line after the last."""
    state, index, flags, current_header_count, current_header_size = run

    def advance_header_size(amount: int = 1) -> None:
        nonlocal current_header_size
        current_header_size += amount
        if current_header_size > self.max_header_size:
            raise MultipartParseError("Maximum header size exceeded", offset=i)

    while i < length and state in _HEADER_STATES:
        c = data[i]

        if state == MultipartState.HEADER_FIELD_START:
            # Mark the start of a header field here, reset the index, and
            # continue parsing our header field.
            index = 0

            if c != CR:
                current_header_count += 1
                if current_header_count > self.max_header_count:
                    raise MultipartParseError("Maximum header count exceeded", offset=i)
                current_header_size = 0

            # Set a mark of our header field.
            self.marks["header_field"] = i

            # Notify that we're starting a header if the next character is
            # not a CR; a CR at the beginning of the header will cause us
            # to stop parsing headers in the MultipartState.HEADER_FIELD state,
            # below.
            if c != CR:
                self.callback("header_begin")

            # Move to parsing header fields.
            state = MultipartState.HEADER_FIELD
            i -= 1

        elif state == MultipartState.HEADER_FIELD:
            # If we've reached a CR at the beginning of a header, it means
            # that we've reached the second of 2 newlines, and so there are
            # no more headers to parse.
            if c == CR and index == 0:
                self.marks.pop("header_field", None)
                state = MultipartState.HEADERS_ALMOST_DONE
                i += 1
                continue

            # The field name runs until the colon; jump straight to it and
            # validate the whole span at once instead of byte by byte.
            colon = data.find(b":", i, length)
            end = colon if colon != -1 else length

            # Enforce the size limit before slicing and validating, so an oversized header
            # name fails fast instead of copying and scanning a potentially huge span.
            advance_header_size(end - i if colon == -1 else end - i + 1)

            field = data[i:end]
            if field.translate(None, TOKEN_CHARS):
                bad = next(b for b in field if b not in TOKEN_CHARS_SET)
                bad_i = i + field.index(bad)
                msg = "Found invalid character %r in header at %d" % (bad, bad_i)
                self.logger.warning(msg)
                raise MultipartParseError(msg, offset=bad_i)

            index += end - i
            if colon == -1:
                # Field name continues into the next chunk.
                i = length
            else:
                # A 0-length header is an error.
                if index == 0:
                    msg = "Found 0-length header at %d" % (i,)
                    self.logger.warning(msg)
                    raise MultipartParseError(msg, offset=i)

                # Call our callback with the header field.
                i = colon
                _data_callback(self, data, length, "header_field", i)

                # Move to parsing the header value.
                state = MultipartState.HEADER_VALUE_START

        elif state == MultipartState.HEADER_VALUE_START:
            # Skip leading spaces.
            if c == SPACE:
                advance_header_size()
                i += 1
                continue

            # Mark the start of the header value.
            self.marks["header_value"] = i

            # Move to the header-value state, reprocessing this character.
            state = MultipartState.HEADER_VALUE
            i -= 1

        elif state == MultipartState.HEADER_VALUE:
            # The value runs until the terminating CR; jump straight to it
            # instead of inspecting every byte.
            cr = data.find(b"\r", i, length)
            end = cr if cr != -1 else length
            advance_header_size(end - i)
            if cr != -1:
                i = cr
                _data_callback(self, data, length, "header_value", i)
                self.callback("header_end")
                current_header_size = 0
                state = MultipartState.HEADER_VALUE_ALMOST_DONE
            else:
                i = length

        elif state == MultipartState.HEADER_VALUE_ALMOST_DONE:
            # The last character should be a LF.  If not, it's an error.
            if c != LF:
                msg = f"Did not find LF character at end of header (found {c!r})"
                self.logger.warning(msg)
                raise MultipartParseError(msg, offset=i)

            # Move back to the start of another header.  Note that if that
            # state detects ANOTHER newline, it'll trigger the end of our
            # headers.
            state = MultipartState.HEADER_FIELD_START

        elif state == MultipartState.HEADERS_ALMOST_DONE:
            # We're almost done our headers.  This is reached when we parse
            # a CR at the beginning of a header, so our next character
            # should be a LF, or it's an error.
            if c != LF:
                msg = f"Did not find LF at end of headers (found {c!r})"
                self.logger.warning(msg)
                raise MultipartParseError(msg, offset=i)

            self.callback("headers_finished")
            state = MultipartState.PART_DATA_START

        # Move to the next byte.
        i += 1

    run[:] = state, index, flags, current_header_count, current_header_size
    return i


def _part_data(self, data: bytes, length: int, i: int, run: list) -> int:
    """0.0.32's part data, up to the boundary that ends it; ``_delimiter_at`` finds where it may start."""
    boundary = self.boundary
    boundary_length = len(boundary)
    state, index, flags, current_header_count, current_header_size = run
    while i < length and state in _PART_STATES:
        c = data[i]

        if state == MultipartState.PART_DATA_START:
            # Mark the start of our part data.
            self.marks["part_data"] = i

            # Start processing part data, including this character.
            state = MultipartState.PART_DATA
            i -= 1

        elif state == MultipartState.PART_DATA:
            # We're processing our part data right now.  During this, we
            # need to efficiently search for our boundary, since any data
            # on any number of lines can be a part of the current data.

            # Save the current value of our index.  We use this in case we
            # find part of a boundary, but it doesn't match fully.
            prev_index = index

            # If our index is 0, we're starting a new part, so start our
            # search.
            if index == 0:
                # The most common case is likely to be that the whole
                # boundary is present in the buffer.  One search is much
                # faster than iterating here, also past occurrences that
                # cannot end the part.
                i0 = _delimiter_at(self, data, i, length)
                if i0 >= 0:
                    # We matched the whole boundary string.
                    index = boundary_length - 1
                    i = i0 + boundary_length - 1
                    c = data[i]
                else:
                    # No whole boundary, but the tail may hold a partial one
                    # that completes in the next chunk. Boundary starts with
                    # CR, which an RFC boundary contains nowhere else, so the
                    # last CR in the tail is the only candidate prefix start.
                    k = data.rfind(boundary[:1], max(i, length - boundary_length + 1), length)
                    if k != -1 and boundary.startswith(data[k:length]):
                        index = length - k
                    # Carry the partial via index; the end-of-chunk flush
                    # emits the data before it and re-marks the lookbehind.
                    i = length
                    continue

            # Now, we have a couple of cases here.  If our index is before
            # the end of the boundary...
            if index < boundary_length:
                # If the character matches...
                if boundary[index] == c:
                    # The current character matches, so continue!
                    index += 1
                else:
                    index = 0

            # Our index is equal to the length of our boundary!
            elif index == boundary_length:
                # First we increment it.
                index += 1

                # Now, if we've reached a newline, we need to set this as
                # the potential end of our boundary.
                if c == CR:
                    flags |= FLAG_PART_BOUNDARY

                # Otherwise, if this is a hyphen, we might be at the last
                # of all boundaries.
                elif c == HYPHEN:
                    flags |= FLAG_LAST_BOUNDARY

                # Otherwise, we reset our index, since this isn't either a
                # newline or a hyphen.
                else:
                    index = 0

            # Our index is right after the part boundary, which should be
            # a LF.
            elif index == boundary_length + 1:
                # If we're at a part boundary (i.e. we've seen a CR
                # character already)...
                if flags & FLAG_PART_BOUNDARY:
                    # We need a LF character next.
                    if c == LF:
                        # Unset the part boundary flag.
                        flags &= ~FLAG_PART_BOUNDARY

                        # We have identified a boundary, callback for any data before it.
                        _data_callback(self, data, length, "part_data", i - index)
                        # Callback indicating that we've reached the end of
                        # a part, and are starting a new one.
                        self.callback("part_end")
                        self.callback("part_begin")
                        current_header_count = 0
                        current_header_size = 0

                        # Move to parsing new headers.
                        index = 0
                        state = MultipartState.HEADER_FIELD_START
                        i += 1
                        continue

                    # We didn't find an LF character, so no match.  Reset
                    # our index and clear our flag.
                    index = 0
                    flags &= ~FLAG_PART_BOUNDARY

                # Otherwise, if we're at the last boundary (i.e. we've
                # seen a hyphen already)...
                elif flags & FLAG_LAST_BOUNDARY:
                    # We need a second hyphen here.
                    if c == HYPHEN:
                        # We have identified a boundary, callback for any data before it.
                        _data_callback(self, data, length, "part_data", i - index)
                        # Callback to end the current part, and then the
                        # message.
                        self.callback("part_end")
                        self.callback("end")
                        state = MultipartState.END
                    else:
                        # No match, so reset index.
                        index = 0

            # Otherwise, our index is 0.  If the previous index is not, it
            # means we reset something, and we need to take the data we
            # thought was part of our boundary and send it along as actual
            # data.
            if index == 0 and prev_index > 0:
                # Overwrite our previous index.
                prev_index = 0

                # Re-consider the current character, since this could be
                # the start of the boundary itself.
                i -= 1

        # Move to the next byte.
        i += 1

    run[:] = state, index, flags, current_header_count, current_header_size
    return i


def _multipart_write(self, data: bytes, length: int) -> int:
    """0.0.32's ``MultipartParser._internal_write``: each state group runs until the state leaves it.

    State, index, flags and the header counts persist between calls to this function, saved only when the
    whole chunk was parsed, as before."""
    run = [self.state, self.index, self.flags, self._current_header_count, self._current_header_size]
    i = 0
    while i < length:
        if run[0] in _HEADER_STATES:
            i = _headers(self, data, length, i, run)
        elif run[0] in _PART_STATES:
            i = _part_data(self, data, length, i, run)
        else:
            i = _delimiters(self, data, length, i, run)

    # We call our callbacks with any remaining data.  Note that we pass
    # the 'remaining' flag, which sets the mark back to 0 instead of
    # deleting it, if it's found.  This is because, if the mark is found
    # at this point, we assume that there's data for one of these things
    # that has been parsed, but not yet emitted.  And, as such, it implies
    # that we haven't yet reached the end of this 'thing'.  So, by setting
    # the mark to 0, we cause any data callbacks that take place in future
    # calls to this function to start from the beginning of that buffer.
    _data_callback(self, data, length, "header_field", length, True)
    _data_callback(self, data, length, "header_value", length, True)
    _data_callback(self, data, length, "part_data", length - run[1], True)

    # Save values to locals.
    self.state, self.index, self.flags, self._current_header_count, self._current_header_size = run

    # Return our data length to indicate no errors, and that we processed
    # all of it.
    return length


def enable() -> bool:
    """Apply both fixes when python-multipart 0.0.32 is loaded; idempotent. True when they are in place.

    The parsers look ``_internal_write`` up on their class per ``write``; Starlette's ``formparsers`` and
    ``requests`` call ``parse_options_header`` by the name they imported, so both are rebound beside the
    module's own."""
    if python_multipart.__version__ != _MULTIPART_VERSION:
        return False
    from starlette import formparsers, requests

    _upstream.QuerystringParser._internal_write = _querystring_write
    _upstream.MultipartParser._internal_write = _multipart_write
    for module in (_upstream, formparsers, requests):
        module.parse_options_header = parse_options_header
    return True
