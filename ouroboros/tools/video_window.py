"""Cut one local recording for a model: timestamped frames, an interval's sound, an interval as a clip.

``cut`` serves ``extract_video_frames``. A clip's picture and sound spans come
from its emitted tracks, never from the requested interval.

The caller owns file admission and dispatch, and hands over a private copy: every pass reads the same bytes.
FFmpeg never receives a model-authored filter, playlist or URL. Packet statistics pair each encoded JPEG with its
actual presentation time; neither a seek target nor the nominal frame rate is a timestamp.
"""
from __future__ import annotations

import io
import json
import math
import os
import shutil
import subprocess
import time
import wave
from fractions import Fraction
from pathlib import Path
from typing import Iterator, NamedTuple

from ouroboros.tools import shell

_US = 1_000_000
_MAX_PIXELS = 40_000_000
_MAX_JPEG_BYTES = 20 * 1024 * 1024
_TARGET_CLIP_BYTES = 18 * 1024 * 1024
_SAMPLE_RATE = 16_000
_SOUND_SPAN, _CLIP_SPAN = 600 * _US, 120 * _US  # the longest sound and clip of one call
_EARLIER = 10 * _US
_LONGEST = 1e9  # seconds no recording reaches; a larger number is a mistake, not a moment
# Containers that hold their own media: a playlist under a video's name would have ffmpeg open what it lists.
_INPUT = ["-protocol_whitelist", "file", "-format_whitelist",
          "mov,matroska,webm,avi,mpegts,mpeg,mpegvideo,h264,hevc,ivf,mxf,dv,flv,asf,rm,gif,apng,"
          "ogg,wav,w64,mp3,aac,flac,ac3,eac3,amr,aiff,caf,au,wv,ape,tta",
          "-max_streams", "64", "-max_alloc", str(256 * 1024 * 1024),
          "-max_pixels", str(_MAX_PIXELS), "-threads", "2"]


class _Interval(NamedTuple):
    start: int  # microseconds from the recording's start
    end: int
    fps: float
    count: int


class Ask(NamedTuple):
    """One call's wish: moments as the caller spelled them, or ``count`` equal parts of [start, end)."""

    moments: list[str]
    count: int
    start: int | None = None  # microseconds; None: the recording's own start or end
    end: int | None = None
    audio: bool = False
    clip: bool = False


class Source(NamedTuple):
    """What a recording is; None where nothing states it."""

    duration: int | None = None  # microseconds
    picture: bool | None = None
    sound: bool | None = None
    label: str = ""  # "640x360, average fps 25"


class _Stopped(ValueError):
    """ffmpeg gave up by itself: an option it does not know, or media it cannot read. A result that fails this
    module's own check is a plain ValueError and never sends a caller to a less exact command."""

    said = b""  # ffmpeg's stderr, where its command lets it speak


def _s(microseconds: int) -> str:
    """Seconds as short as they are exact: 4, 4.5, 4.466667."""
    return f"{microseconds / _US:.6f}".rstrip("0").rstrip(".")


def parse_bounds(start: object, end: object) -> tuple[int | None, int | None]:
    """An interval's optional bounds in microseconds, checked before any media is opened."""
    for name, value in (("start_seconds", start), ("end_seconds", end)):
        if value is not None and (type(value) not in (int, float) or not 0 <= value < _LONGEST):
            raise ValueError(f"{name} must be a number of seconds from the recording's start.")
    low, high = (None if value is None else round(value * _US) for value in (start, end))
    if high is not None and high <= (low or 0):
        raise ValueError("end_seconds must be after start_seconds.")
    return low, high


def _run(command: list[str], deadline: float, stage: str) -> subprocess.CompletedProcess:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ValueError("Video decoding timed out.")
    try:
        result = shell._tracked_subprocess_run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                               timeout=remaining)
    except subprocess.TimeoutExpired:
        raise ValueError(f"Video {stage} timed out.") from None
    except (OSError, ValueError):
        raise ValueError(f"Could not start video {stage}. Check ffmpeg and ffprobe.") from None
    if result.returncode:
        stopped = _Stopped(f"Video {stage} failed. Check the media streams and use FFmpeg 7 or newer.")
        stopped.said = (result.stderr.encode("utf-8", errors="replace") if isinstance(result.stderr, str)
                        else result.stderr or b"")
        raise stopped
    return result


def _probe_path(ffmpeg: str) -> str | None:
    binary = Path(ffmpeg)
    sibling = binary.with_name("ffprobe" + binary.suffix)
    return str(sibling) if sibling.is_absolute() and sibling.is_file() else shutil.which("ffprobe")


def read_source(ffmpeg: str, path: Path, deadline: float) -> Source:
    """Tracks and length as ffprobe's JSON states them. Where the header has no length (a browser's own recording),
    where it may state the end instead (a start after zero: Matroska, ASF and Ogg give the end then, MPEG and MP4 the
    length) and without ffprobe, the tracks' packets say how far they reach; None when that cannot be read either.
    Without ffprobe a track is said to be missing only when ffmpeg finds none, never when its reading fails
    otherwise or runs out of time."""
    probe = _probe_path(ffmpeg)
    source = Source()
    if probe:
        result = _run([probe, "-v", "quiet", *_INPUT, "-show_entries",
                       "stream=codec_type,width,height,avg_frame_rate:stream_disposition=attached_pic"
                       ":format=duration,start_time,format_name",
                       "-of", "json", "-i", str(path)], deadline, "probe")
        try:
            data = json.loads(result.stdout)
            tracks, form = data["streams"], data["format"]
            shown = next((track for track in tracks if track.get("codec_type") == "video"
                          and not track.get("disposition", {}).get("attached_pic")), None)
            width, height = (int(shown["width"]), int(shown["height"])) if shown else (0, 0)
            late = float(form.get("start_time", 0)) > 0 and "mpeg" not in form.get("format_name", "")
            source = Source(None if late else round(float(form.get("duration", 0)) * _US) or None, bool(shown),
                            any(track.get("codec_type") == "audio" for track in tracks),
                            f"{width}x{height}, average fps {_rate(shown)}" if shown else "")
        except (KeyError, ValueError, TypeError, OverflowError, AttributeError):
            raise ValueError("No readable media tracks.") from None
    if not source.duration:
        limit = min(deadline, time.monotonic() + 30)  # the frames matter more than the length of a slow, huge file
        (shown, seen), (heard, held) = (_track_end(ffmpeg, path, track, limit) for track in ("V", "a"))
        source = source._replace(duration=max(seen or 0, held or 0) or None)
        if not probe and True in (shown, heard):
            source = source._replace(picture=shown, sound=heard)
    return source


def _track_end(ffmpeg: str, path: Path, track: str, deadline: float) -> tuple[bool | None, int | None]:
    """Whether the recording has such a track and where its last packet ends; None where that is unknown. Missing
    is said only on ffmpeg's word: a map that matches no stream, or a track without a single packet. Nothing is
    decoded or written: the segment muxer's list states the end in one row, however long the recording is."""
    try:
        rows = _run([ffmpeg, "-nostdin", "-v", "error", *_INPUT, "-i", str(path), "-map", f"0:{track}:0", "-c", "copy",
                     "-avoid_negative_ts", "disabled", "-f", "segment", "-segment_time", "90000", "-strftime", "1",
                     "-segment_format", "framecrc", "-segment_list", "pipe:1", "-segment_list_type", "csv",
                     os.devnull], deadline, "length reading").stdout
    except _Stopped as stopped:  # FFmpeg 4.2-9.1 say so in these words; their exit codes differ
        return (False if b"matches no streams" in stopped.said else None), None
    except ValueError:
        return None, None
    if not rows.strip():
        return False, None  # ffmpeg copied the track and found not a single packet in it
    try:
        return True, round(float(rows.rsplit(b",", 1)[1]) * _US)
    except (ValueError, IndexError):
        return True, None  # its packets are there, but the list states no end


def _rate(track: dict) -> str:
    try:
        rate = float(Fraction(track.get("avg_frame_rate", "0/0")))
    except (ZeroDivisionError, ValueError, TypeError, OverflowError):
        rate = 0
    return f"{rate:.6g}" if rate > 0 else "unknown"


def _seek(ffmpeg: str, path: Path, at: int) -> list[str]:
    # Times count from the recording's start, whatever timestamp its container begins with.
    return [ffmpeg, "-nostdin", "-v", "quiet", "-xerror", "-copyts", "-start_at_zero", "-ss", f"{max(0, at)}us",
            *_INPUT, "-i", str(path)]


def _scale(width: int) -> str:
    return f"scale='min(iw,{width})':'min(ih,1280)':force_original_aspect_ratio=decrease:force_divisible_by=2"


def _frames(ffmpeg: str, path: Path, interval: _Interval, deadline: float,
            out: Path | None = None) -> list[tuple[int | None, bytes]]:
    """First actual frame in each occupied bin with the time its packet states; no constant-rate resampling,
    nothing repeated. Keeps the recording's own size."""
    frames = _frame_pass(ffmpeg, path, interval, interval.start, deadline, out)
    # An MPEG stream has no keyframe index, so a seek there can open after its target and pass real frames by.
    # Only a frame at the start itself shows none was passed: any later or no first frame gets a look from earlier.
    if interval.start and not (frames and (frames[0][0] is None or frames[0][0] <= interval.start)):
        if out:
            out.unlink(missing_ok=True)
        frames = _frame_pass(ffmpeg, path, interval, interval.start - _EARLIER, deadline, out)
    return frames


def _frame_pass(ffmpeg: str, path: Path, interval: _Interval, at: int, deadline: float,
                out: Path | None) -> list[tuple[int | None, bytes]]:
    # Half a microsecond compensates for rounding to AVTB at a bin edge (e.g. 1/3 s).
    start, end, fps, count = interval
    filters = f"settb=AVTB,trim=start_pts={start}:end_pts={end}"
    if count > 1:
        factor = f"*{fps}/{_US}"
        filters += (f",select='isnan(prev_selected_pts)+gt(floor((pts-{start}+0.5){factor}),"
                    f"floor((prev_selected_pts-{start}+0.5){factor}))'")
    limit = _MAX_JPEG_BYTES * count
    result = _run([*_seek(ffmpeg, path, at), "-map", "0:V:0", "-vf", filters,
                   "-frames:v", str(count), "-threads", "1", "-fps_mode", "passthrough", "-enc_time_base", "filter",
                   "-stats_mux_pre", "pipe:2", "-stats_mux_pre_fmt", "{pts} {tb} {size}",
                   # Explicit full range also lets the JPEG encoder close on an empty quartile.
                   "-q:v", "3", "-pix_fmt", "yuvj420p", "-c:v", "mjpeg", "-fs", str(limit),
                   "-f", "image2pipe", "-n", str(out or "pipe:1")],
                  deadline, "frame extraction")
    data = out.read_bytes() if out else result.stdout
    frames: list[tuple[int | None, bytes]] = []
    offset = 0
    # Only the muxer's records go to stderr (-v quiet), never parse source tags or diagnostic text.
    for row in result.stderr.splitlines():
        try:
            pts, base, size = row.split()
            stamp, length = int(pts), int(size)
        except ValueError:
            raise ValueError("Invalid FFmpeg frame statistics.") from None
        jpeg = data[offset:offset + length]
        if (base != b"1/1000000" or not start <= stamp < end or (frames and stamp <= frames[-1][0])
                or len(jpeg) != length or not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9")):
            raise ValueError("Invalid JPEG or presentation timestamp in the requested interval.")
        frames.append((stamp, jpeg))
        offset += length
    if out and data and not frames:
        return [(None, data)]  # a picture without its packet record: its own time is unknown
    if len(frames) > count or offset != len(data) or offset >= limit:
        raise ValueError("Incomplete or oversized frame output; request fewer or smaller frames.")
    return frames


def _sampled(ffmpeg: str, path: Path, start: int, end: int, count: int,
             deadline: float) -> Iterator[tuple[int, int, tuple[int, bytes] | None]]:
    """Each of ``count`` equal parts of [start, end) in order: its bounds and its first actual frame, or None."""
    span = end - start
    edges = [start + (2 * span * index + count) // (2 * count) for index in range(count + 1)]
    parts = list(zip(edges, edges[1:]))
    if span <= count * 2 * _US:  # parts this short share one pass over the interval
        fps = count * _US / span
        frames = {math.floor((frame[0] - start + 0.5) * fps / _US): frame  # the bin ffmpeg's own select gave it
                  for frame in _frames(ffmpeg, path, _Interval(start, end, fps, count), deadline)}
        for index, (low, high) in enumerate(parts):
            yield low, high, frames.get(index)
        return
    for low, high in parts:  # a longer part gets its own seek: a long recording is never decoded whole
        frames = _frames(ffmpeg, path, _Interval(low, high, 0, 1), deadline)
        yield low, high, frames[0] if frames else None


def _trimmed_sound(start: int, end: int, rate: int) -> str:
    # Trim on the same timeline as the frames. Preserve a delayed audio start
    # with silence, but do not manufacture a track when there were no samples.
    return (f"atrim=start={start}us:end={end}us,asetpts=PTS-({start})/{_US}/TB,"
            f"aresample={rate}:async=1:first_pts=0")


def _audio(ffmpeg: str, path: Path, interval: _Interval, deadline: float) -> bytes:
    start, end = interval.start, interval.end
    samples = (end - start) * _SAMPLE_RATE // _US
    if not samples:
        raise ValueError("The requested interval is shorter than one audio sample.")
    pcm = _run([*_seek(ffmpeg, path, start - _EARLIER), "-map", "0:a:0", "-af",
                f"{_trimmed_sound(start, end, _SAMPLE_RATE)},atrim=end_sample={samples}",
                "-ac", "1", "-ar", str(_SAMPLE_RATE), "-fs", str(samples * 2), "-f", "s16le", "pipe:1"],
               deadline, "audio extraction (audio track required)").stdout
    if not pcm or len(pcm) % 2 or len(pcm) > samples * 2:
        raise ValueError("No valid audio samples in the requested interval.")
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, _SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return output.getvalue()


def _still(ffmpeg: str, path: Path, moment: int, out: Path, deadline: float) -> int | None:
    """Write the first frame at or after one moment and return its own time. None: ffmpeg stopped at the exact pass
    (before FFmpeg 7 there are no packet statistics, and damaged media stops it too), so this is the plain one-frame
    call's picture, whose time nothing states."""
    try:
        frames = _frames(ffmpeg, path, _Interval(moment, moment + 86400 * _US, 0, 1), deadline, out)
        if not frames:
            raise ValueError("no frame starts at or after it")
        return frames[0][0]
    except _Stopped:
        out.unlink(missing_ok=True)
    except ValueError:
        out.unlink(missing_ok=True)
        raise
    try:
        plain = shell._tracked_subprocess_run(
            [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-ss", _s(moment), *_INPUT, "-i", str(path),
             "-frames:v", "1", "-q:v", "3", "-c:v", "mjpeg", "-f", "image2pipe", "-n", str(out)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=max(0.1, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        out.unlink(missing_ok=True)  # only this call's incomplete frame
        raise ValueError("timeout") from None
    if plain.returncode == 0 and out.exists() and out.stat().st_size:
        return None
    out.unlink(missing_ok=True)
    said = (plain.stderr.decode("utf-8", errors="replace") if isinstance(plain.stderr, bytes)
            else plain.stderr or "").strip()
    if "not on whitelist" in said:
        raise ValueError("not a recording that holds its own media; join a playlist's parts into one file first")
    if "does not contain any stream" in said:
        raise ValueError("the recording has no picture track")
    reason = said.split("\n", 1)[0].rsplit("] ", 1)[-1].replace(str(path), "the file")  # without "[h264 @ 0x…] "
    raise ValueError(reason[:200] or "no frame found")


def _clip(ffmpeg: str, path: Path, start: int, end: int, out: Path, deadline: float) -> dict:
    """Write [start, end) as MP4; only the emitted tracks can attest to their extents."""
    from ouroboros.tools.vision_media import MEDIA_MAX_BYTES

    rate = str(min(4_000_000, _TARGET_CLIP_BYTES * 8 * _US // (end - start) - 96_000))
    rows = _run([*_seek(ffmpeg, path, start - _EARLIER), "-map", "0:V:0", "-map", "0:a:0?", "-vf",
                 f"settb=AVTB,trim=start_pts={start}:end_pts={end},setpts=PTS-({start}),{_scale(1280)},format=yuv420p",
                 "-af", _trimmed_sound(start, end, 48_000), "-fps_mode", "passthrough", "-enc_time_base:v", "filter",
                 "-stats_mux_pre:v", "pipe:2", "-stats_mux_pre_fmt:v", "v {pts} {tb}",
                 "-stats_mux_pre:a", "pipe:2", "-stats_mux_pre_fmt:a", "a {pts} {tb}",
                 # Frames in display order, the last one lasting: otherwise a reader drops it at the track's end.
                 "-bf", "0", "-bsf:v", "setts=duration=max(DURATION\\,1000)",
                 "-b:v", rate, "-maxrate", rate, "-bufsize", rate,
                 # FFmpeg 9.1's other two AAC coders never return from some tones that begin abruptly.
                 "-c:a", "aac", "-aac_coder", "fast", "-b:a", "96k",
                 "-movflags", "+faststart", "-f", "mp4", "-n", str(out)], deadline, "clip").stderr
    if not 0 < out.stat().st_size <= MEDIA_MAX_BYTES:
        raise ValueError(f"The encoded MP4 exceeds the {MEDIA_MAX_BYTES}-byte inline limit or is empty; request a shorter clip.")
    stamps: dict[str, list[int]] = {"v": [], "a": []}
    try:
        for kind, pts, base in (row.split() for row in rows.decode("ascii").splitlines()):
            stamps[kind].append(start + round(int(pts) * Fraction(base) * _US))
    except (KeyError, ValueError, ZeroDivisionError):
        raise ValueError("Invalid FFmpeg frame statistics.") from None
    times, heard = sorted(stamps["v"]), stamps["a"]
    if not times or times[0] < start or times[-1] >= end:
        raise ValueError("No video frames with timestamps inside the requested interval.")
    return {"file": out.name, "range_sec": [start / _US, end / _US], "frames": len(times),
            "pts_sec": [times[0] / _US, times[-1] / _US], "sound": bool(heard),
            **_clip_tracks(ffmpeg, out, times[0], end, deadline)}


def _clip_tracks(ffmpeg: str, out: Path, first_picture: int, end: int, deadline: float) -> dict:
    """Read the closed MP4 header: audio encoder padding and the length of the last video frame are mux facts.

    Align file times with the first frame's known source PTS. The file's own
    start can be after the requested start when no track starts at that boundary.
    ffmpeg without ffprobe still provides a clip, with no claimed track spans.
    """
    if not (probe := _probe_path(ffmpeg)):
        return {}
    try:
        data = json.loads(_run([probe, "-v", "quiet", "-show_entries", "stream=codec_type,start_time,duration:"
                               "format=start_time", "-of", "json", "-i", str(out)], deadline, "clip track probe").stdout)
        first = next(stream for stream in data["streams"] if stream.get("codec_type") == "video")
        offset = first_picture - round(float(first["start_time"]) * _US)
        zero = offset + round(float(data["format"]["start_time"]) * _US)
    except (ValueError, KeyError, AttributeError, StopIteration, TypeError, OverflowError):
        return {}
    facts: dict = {"zero_sec": zero / _US}
    for stream in data["streams"]:
        kind = {"video": "picture", "audio": "sound"}.get(stream.get("codec_type"))
        if kind:
            try:
                start = offset + round(float(stream["start_time"]) * _US)
                stop = min(end, start + round(float(stream["duration"]) * _US))
            except (ValueError, KeyError, TypeError, OverflowError):
                continue
            if 0 <= start < stop:
                facts[f"{kind}_range_sec"] = [start / _US, stop / _US]
    return facts


def cut(ffmpeg: str, path: Path, folder: Path, ask: Ask, deadline: float) -> dict:
    """Write what one call asks for into ``folder`` and return its facts: each file with the times it holds, and in
    ``gaps`` what was asked and not cut. Nothing here depends on which model will look at the files."""
    facts: dict = {"duration_sec": None, "picture": None, "picture_format": None, "sound": None, "range_sec": None,
                   "frames": [], "empty_sec": [], "sound_file": None, "clip_file": None, "gaps": []}
    frames, gaps = facts["frames"], facts["gaps"]
    tried = _moments(ffmpeg, path, folder, ask.moments[:ask.count], facts, deadline)
    if rest := ask.moments[ask.count:]:
        gaps.append(f"{len(rest)} moment(s) past max_frames={ask.count} not cut: {', '.join(rest[:20])}"
                    + (", …" if len(rest) > 20 else ""))
    bare = bool(ask.moments) and ask[2:] == (None, None, False, False)
    if bare and (not tried or frames and all(frame["pts_sec"] is None for frame in frames)):
        return facts  # no moment was a number, or only the plain one-frame call worked: nothing more is stated
    try:
        source = read_source(ffmpeg, path, deadline)
    except ValueError:
        source = Source()  # the cuts below say what ffmpeg has against the file
    length = source.duration
    facts.update(duration_sec=length and length / _US, picture=source.picture, picture_format=source.label or None,
                 sound=source.sound)
    if not bare or source.picture is False:
        start, end = ask.start or 0, length if ask.end is None else ask.end
        if length and end > length:
            gaps.append(f"the recording ends at {_s(length)} s, before the asked {_s(end)} s")
            end = length
        if length and start >= length:
            gaps.append(f"nothing starts at {_s(start)} s: the recording is {_s(length)} s long")
        else:
            _interval(ffmpeg, path, folder, ask, source, (start, end), facts, deadline)
    return facts


def _moments(ffmpeg: str, path: Path, folder: Path, moments: list[str], facts: dict, deadline: float) -> int:
    """Cut each moment that is a number of seconds; returns how many were."""
    failed: dict[str, list[str]] = {}
    tried = 0
    for index, spoken in enumerate(moments, 1):
        try:
            moment = float(spoken)
        except ValueError:
            moment = -1
        if not 0 <= moment < _LONGEST:
            failed.setdefault(f"invalid timestamp {spoken!r}", [])
            continue
        tried += 1
        out = folder / f"frame_{index:02d}_{spoken}s.jpg"
        try:
            pts = _still(ffmpeg, path, round(moment * _US), out, deadline)
        except ValueError as exc:
            failed.setdefault(str(exc), []).append(spoken)
            continue
        if pts is not None:
            out = out.rename(folder / f"frame_{index:02d}_pts{pts / _US:.6f}s.jpg")
        facts["frames"].append({"file": out.name, "asked_sec": moment, "pts_sec": None if pts is None else pts / _US})
    facts["gaps"] += [f"{', '.join(asked)} s: {reason}" if asked else reason for reason, asked in failed.items()]
    return tried


def _interval(ffmpeg: str, path: Path, folder: Path, ask: Ask, source: Source, span: tuple[int, int | None],
              facts: dict, deadline: float) -> None:
    """The frames, sound and clip of [start, end); ``end`` None: the recording's length could not be read."""
    start, end = span
    frames, gaps = facts["frames"], facts["gaps"]
    facts["range_sec"] = [start / _US, end and end / _US]
    if not ask.moments and source.picture is not False:
        stop = end or start + ask.count * _US
        _parts(ffmpeg, path, folder, ask, (start, stop), facts, deadline)
        if not end:
            facts["range_sec"][1] = stop / _US
            if frames:
                gaps.append(f"the recording's length could not be read: frames come from {_s(start)}-{_s(stop)} s only")
    if ask.audio or not source.picture and not frames:
        stop = start + _SOUND_SPAN if not end else min(end, start + _SOUND_SPAN)
        try:
            if source.sound is False:
                raise ValueError("the recording has no sound track")
            wav = _audio(ffmpeg, path, _Interval(start, stop, 0, 1), deadline)
        except ValueError as exc:
            if ask.audio or source.picture is False:
                gaps.append(f"sound {_s(start)}-{_s(stop)} s: {exc}")
        else:
            held = start + (len(wav) - 44) // 2 * _US // _SAMPLE_RATE
            name = f"sound_{_s(start)}-{_s(held)}s.wav"
            (folder / name).write_bytes(wav)
            facts["sound_file"] = {"file": name, "range_sec": [start / _US, held / _US],
                                   "silent": wav.count(0, 44) == len(wav) - 44}  # every sample is zero, no threshold
            if held < stop - _US // 10:
                gaps.append(f"the sound ends at {_s(held)} s")
            elif stop != end:
                gaps.append(f"sound after {_s(stop)} s not cut; continue with start_seconds={_s(stop)}")
    if ask.clip:
        stop = start + _CLIP_SPAN if not end else min(end, start + _CLIP_SPAN)
        out = folder / f"clip_{_s(start)}-{_s(stop)}s.mp4"
        try:
            if source.picture is False:
                raise ValueError("the recording has no picture track; its sound is the sound file")
            row = _clip(ffmpeg, path, start, stop, out, deadline)
        except (OSError, ValueError) as exc:
            out.unlink(missing_ok=True)
            gaps.append(f"clip {_s(start)}-{_s(stop)} s: {exc}")
        else:
            facts["clip_file"] = row
            if (sound_range := row.get("sound_range_sec")) and sound_range[1] < (stop - _US // 10) / _US:
                gaps.append(f"the clip's sound ends at {_s(round(sound_range[1] * _US))} s")
            if stop != end:
                gaps.append(f"clip after {_s(stop)} s not cut; continue with start_seconds={_s(stop)}")


def _parts(ffmpeg: str, path: Path, folder: Path, ask: Ask, span: tuple[int, int], facts: dict,
           deadline: float) -> None:
    """The first frame of each equal part. When ffmpeg stops before it states any time, the whole recording can still
    be looked at from the moments its parts start at; of an interval, nothing would say that a frame lies inside."""
    start, stop = span
    count = min(ask.count, max(1, (stop - start) // 1000))
    frames, empty, reached = facts["frames"], facts["empty_sec"], start
    try:
        for low, reached, frame in _sampled(ffmpeg, path, start, stop, count, deadline):
            if frame:
                name = f"frame_{len(frames) + 1:02d}_pts{frame[0] / _US:.6f}s.jpg"
                (folder / name).write_bytes(frame[1])
                frames.append({"file": name, "asked_sec": None, "pts_sec": frame[0] / _US})
            elif empty and empty[-1][1] == low / _US:
                empty[-1][1] = reached / _US
            else:
                empty.append([low / _US, reached / _US])
    except ValueError as exc:
        untimed = isinstance(exc, _Stopped) and reached == start
        if untimed and not ask.start and ask.end is None:
            _moments(ffmpeg, path, folder, [_s((stop * index) // count) for index in range(count)], facts, deadline)
            return
        facts["gaps"].append(f"frames {_s(reached)}-{_s(stop)} s: {exc}" + (
            " Moments named in timestamps can still be cut, their own times unknown." if untimed else ""))


def describe(name: str, facts: dict) -> str:
    """The same facts in words, for the model that asked."""
    def seconds(pair: list) -> str:
        return "-".join(f"{value:.6f}".rstrip("0").rstrip(".") for value in pair)

    picture, sound, frames = facts["picture"], facts["sound"], facts["frames"]
    known = [f"{seconds([facts['duration_sec']])} s long" if facts["duration_sec"] else "",
             "no picture track" if picture is False else facts["picture_format"] and f"picture {facts['picture_format']}",
             "" if sound is None else "with sound" if sound else "no sound track"]
    lines = [f"{name}: {', '.join(filter(None, known))}."] if any(known) else []
    timed = [row for row in frames if row["pts_sec"] is not None]
    if timed:
        lines.append("Each frame with pts in its name is the first that really starts "
                     + (f"in its equal part of {seconds(facts['range_sec'])} s" if timed[0]["asked_sec"] is None
                        else "at or after its asked moment")
                     + "; pts is its own time, in seconds from the recording's start.")
    if len(timed) < len(frames):
        lines.append("A frame named by its asked second alone is the first picture ffmpeg gave from there on; its own "
                     "time is unknown (FFmpeg 7 or newer states it for an intact recording).")
    if frames:
        lines.append("Nothing between the frames was looked at.")
    if moved := [f"{seconds([row['asked_sec']])} -> {seconds([row['pts_sec']])}" for row in timed
                 if row["asked_sec"] is not None and row["pts_sec"] - row["asked_sec"] > 0.1]:
        lines.append(f"Asked second -> the next frame's own: {', '.join(moved)}. Until then the earlier picture stays.")
    if facts["empty_sec"]:
        lines.append(f"No frame starts in {', '.join(map(seconds, facts['empty_sec']))} s: the earlier picture stays on "
                     "screen there, or the picture track has ended.")
    if row := facts["sound_file"]:
        lines.append(f"Sound: {seconds(row['range_sec'])} s, mono WAV; its 0 s is {seconds(row['range_sec'][:1])} s of "
                     "the recording, and zeros stand where the recording has no samples."
                     + (" Every sample of it is zero." if row["silent"] else ""))
    if row := facts["clip_file"]:
        zero = (f"its 0 s is {seconds([row['zero_sec']])} s of the recording" if "zero_sec" in row
                else "the alignment of its 0 s is unknown")
        lines.append(f"Clip: MP4 from the {seconds(row['range_sec'])} s interval; {zero}. "
                     f"It holds the recording's own {row['frames']} frame(s), starting at {seconds(row['pts_sec'])} s.")
        for track in ("picture", "sound") if row["sound"] else ("picture",):
            span = row.get(f"{track}_range_sec")
            lines.append(f"Clip {track}: {seconds(span) + ' s' if span else 'span unknown'}.")
        if not row["sound"]:
            lines.append("Clip has no sound.")
    if facts["gaps"]:
        lines.append("Gaps:\n" + "\n".join(f"- {gap}" for gap in facts["gaps"]))
    return "\n".join(lines)
