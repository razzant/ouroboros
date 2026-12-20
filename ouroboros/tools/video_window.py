"""Decode one local video overview or interval for vlm_query, following Praxis Relay's video_read.

The caller owns file admission and dispatch. FFmpeg never receives a model-authored
filter, playlist or URL. Packet statistics pair each encoded JPEG with its actual
presentation time; neither a seek target nor the nominal frame rate is a timestamp.
"""
from __future__ import annotations

import io
import json
import math
import shutil
import subprocess
import time
import wave
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

from ouroboros.tools import media, shell

_US = 1_000_000
_MAX_PIXELS = 40_000_000
_MAX_JPEG_BYTES = 20 * 1024 * 1024
_SAMPLE_RATE = 16_000
_INPUT = ["-protocol_whitelist", "file", "-format_whitelist", "mov,matroska,webm,avi",
          "-max_streams", "64", "-max_alloc", str(256 * 1024 * 1024),
          "-max_pixels", str(_MAX_PIXELS), "-threads", "2"]


class _Interval(NamedTuple):
    start: int  # microseconds from the container start
    end: int
    fps: float
    count: int


def parse_window(window: dict) -> tuple[_Interval | None, int, bool]:
    """Validate the entire request before the caller copies any media."""
    fields = {"start_seconds", "end_seconds", "fps"}
    if not isinstance(window, dict) or window.keys() - fields - {"width", "audio"}:
        raise ValueError("video_window must be an object with only start_seconds, end_seconds, fps, width and audio.")
    audio = window.get("audio", False)
    if type(audio) is not bool:
        raise ValueError("video_window.audio must be a boolean.")
    detail = bool(fields.intersection(window))
    width = window.get("width", 768 if detail else 384)
    if type(width) is not int or not 64 <= width <= 1280:
        raise ValueError("video_window.width must be an integer from 64 to 1280.")
    if not detail:
        return None, width, audio
    if any(type(window.get(key)) not in (int, float) for key in fields):
        raise ValueError("A detail window requires numeric start_seconds, end_seconds and fps.")
    start, end, fps = window["start_seconds"], window["end_seconds"], window["fps"]
    if not (0 <= start < end <= 86400 and 0.01 <= fps <= 120):
        raise ValueError("Use 0 <= start_seconds < end_seconds <= 86400 and 0.01–120 fps.")
    start_us, end_us = round(start * _US), round(end * _US)
    if start_us >= end_us or end_us - start_us > 120 * _US:
        # One scale for the limit, the bin count and the decoder: 128.3 - 8.3 is
        # 120.00000000000001 in seconds, and rounding the bounds may land on the limit.
        raise ValueError("The interval is empty at microsecond precision or longer than 120 seconds.")
    count = max(1, math.ceil((end_us - start_us) * fps / _US - 1e-8))
    if count > 16:
        raise ValueError("Request at most 16 frames: shorten the interval or lower fps.")
    return _Interval(start_us, end_us, fps, count), width, audio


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
        raise ValueError(f"Video {stage} failed. Check the media streams and use FFmpeg 7 or newer.")
    return result


def _probe(ffmpeg: str, path: Path, deadline: float) -> tuple[int, int, str]:
    binary = Path(ffmpeg)
    sibling = binary.with_name("ffprobe" + binary.suffix)
    probe = str(sibling) if sibling.is_absolute() and sibling.is_file() else shutil.which("ffprobe")
    if not probe:
        raise ValueError("Video windows need ffprobe beside ffmpeg or on PATH.")
    result = _run([probe, "-v", "quiet", *_INPUT, "-select_streams", "V:0", "-show_entries",
                   "stream=width,height,avg_frame_rate:format=duration,start_time", "-of", "json", "-i", str(path)],
                  deadline, "probe (MP4/MOV, Matroska/WebM or AVI)")
    try:
        data = json.loads(result.stdout)
        stream, container = data["streams"][0], data["format"]
        width, height = int(stream["width"]), int(stream["height"])
        duration = round(float(container["duration"]) * _US)
        origin = round(float(container.get("start_time", 0)) * _US)
    except (KeyError, IndexError, ValueError, TypeError, OverflowError, AttributeError):
        raise ValueError("No timed video stream with a known duration and dimensions.") from None
    if not (0 < duration <= 86400 * _US and min(width, height) > 0 and width * height <= _MAX_PIXELS):
        raise ValueError("Video must have positive dimensions and duration, at most 40 MP and 24 hours.")
    try:
        rate = float(Fraction(stream.get("avg_frame_rate", "0/0")))
    except (ZeroDivisionError, ValueError, TypeError, OverflowError):
        rate = 0
    fps = f"{rate:.6g}" if rate > 0 else "unknown"
    return duration, origin, f"{width}x{height}, average fps {fps}, reported duration {duration / _US:.6f}s"


def _seek(ffmpeg: str, path: Path, interval: _Interval) -> list[str]:
    return [ffmpeg, "-nostdin", "-v", "quiet", "-xerror", "-copyts", "-ss", f"{interval.start}us",
            *_INPUT, "-i", str(path)]


def _frames(ffmpeg: str, path: Path, interval: _Interval, origin: int, width: int,
            deadline: float) -> list[tuple[int, bytes]]:
    # First actual frame in each occupied bin. Half a microsecond compensates
    # for rounding to AVTB at a bin edge (e.g. 1/3 s); no constant-rate resampling.
    start, end, fps, count = interval
    scale = f"scale='min(iw,{width})':'min(ih,1280)':force_original_aspect_ratio=decrease:force_divisible_by=2"
    filters = f"settb=AVTB,setpts=PTS-({origin}),trim=start_pts={start}:end_pts={end}"
    if count > 1:
        factor = f"*{fps}/{_US}"
        filters += (f",select='isnan(prev_selected_pts)+gt(floor((pts-{start}+0.5){factor}),"
                    f"floor((prev_selected_pts-{start}+0.5){factor}))'")
    result = _run([*_seek(ffmpeg, path, interval), "-map", "0:V:0", "-vf", f"{filters},{scale}",
                   "-frames:v", str(count), "-threads", "1", "-fps_mode", "passthrough", "-enc_time_base", "filter",
                   "-stats_mux_pre", "pipe:2", "-stats_mux_pre_fmt", "{pts} {tb} {size}",
                   # Explicit full range also lets the JPEG encoder close on an empty quartile.
                   "-q:v", "3", "-pix_fmt", "yuvj420p", "-c:v", "mjpeg", "-fs", str(_MAX_JPEG_BYTES),
                   "-f", "image2pipe", "pipe:1"],
                  deadline, "frame extraction")
    frames: list[tuple[int, bytes]] = []
    offset = 0
    # Only the muxer's records go to stderr (-v quiet), never parse source tags or diagnostic text.
    for row in result.stderr.splitlines():
        try:
            pts, base, size = row.split()
            stamp, length = int(pts), int(size)
        except ValueError:
            raise ValueError("Invalid FFmpeg frame statistics.") from None
        jpeg = result.stdout[offset:offset + length]
        if (base != b"1/1000000" or not start <= stamp < end or (frames and stamp <= frames[-1][0])
                or len(jpeg) != length or not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9")):
            raise ValueError("Invalid JPEG or presentation timestamp in the requested interval.")
        frames.append((stamp, jpeg))
        offset += length
    if len(frames) > count or offset != len(result.stdout) or offset >= _MAX_JPEG_BYTES:
        raise ValueError("Incomplete or oversized frame output; request fewer or smaller frames.")
    return frames


def _audio(ffmpeg: str, path: Path, interval: _Interval, origin: int, deadline: float) -> bytes:
    start, end = origin + interval.start, origin + interval.end
    samples = (end - start) * _SAMPLE_RATE // _US
    if not samples:
        raise ValueError("The requested interval is shorter than one audio sample.")
    # Trim on the same timeline as the frames. Preserve a delayed audio start
    # with silence, but do not manufacture a track when there were no samples.
    filters = (f"atrim=start={start}us:end={end}us,asetpts=PTS-({start})/{_US}/TB,"
               f"aresample={_SAMPLE_RATE}:async=1:first_pts=0,atrim=end_sample={samples}")
    pcm = _run([*_seek(ffmpeg, path, interval), "-map", "0:a:0", "-af", filters,
                "-ac", "1", "-ar", str(_SAMPLE_RATE), "-fs", str(samples * 2), "-f", "s16le", "pipe:1"],
               deadline, "audio extraction (audio track required)").stdout
    if not pcm or len(pcm) % 2 or len(pcm) > samples * 2:
        raise ValueError("No valid audio samples in the requested interval.")
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, _SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return output.getvalue()


def decode_window(path: Path, selection: tuple[_Interval | None, int, bool]) -> tuple[str, list[bytes], bytes | None]:
    """Return a coverage receipt, ordered JPEGs and, only on request, a mono PCM16 WAV."""
    detail, width, audio = selection
    ffmpeg = media._resolve_ffmpeg()
    if not ffmpeg:
        raise ValueError("Video windows need ffmpeg and ffprobe.")
    deadline = time.monotonic() + media._VIDEO_FRAME_TIMEOUT_SEC
    duration, origin, source = _probe(ffmpeg, path, deadline)
    span = detail or _Interval(0, duration, 0, 4)
    if span.end > duration:
        raise ValueError(f"Window exceeds the reported duration of {duration / _US:.6f}s.")
    if audio and span.end - span.start > 600 * _US:
        raise ValueError("Audio is limited to 600 seconds. Request a detail window instead.")
    # Seek separately for the overview so a long clip need not be decoded in full.
    intervals = [detail] if detail else [_Interval(duration * i // 4, duration * (i + 1) // 4, 0, 1)
                                         for i in range(4)]
    frames = [frame for part in intervals if part.start < part.end
              for frame in _frames(ffmpeg, path, part, origin, width, deadline)]
    if not frames:
        raise ValueError("No video frames with timestamps inside the requested interval.")
    wav = _audio(ffmpeg, path, span, origin, deadline) if audio else None
    sound = (f"mono PCM16 WAV, {_SAMPLE_RATE} Hz, {(len(wav) - 44) / (2 * _SAMPLE_RATE):.6f}s "
             "(gaps may include silence)" if wav else "not requested")
    coverage = f"detail at {detail.fps:g} requested fps" if detail else "overview by quartile"
    timestamps = ", ".join(f"{pts / _US:.6f}" for pts, _ in frames)
    note = (f"Local video samples only ({source}); {coverage} [{span.start / _US:.6f}, {span.end / _US:.6f})s. "
            f"{len(frames)}/{span.count} bins sampled; JPEG PTS in order (seconds from container start): "
            f"{timestamps}. Unsampled frames omitted. Audio: {sound}.")
    return note, [jpeg for _, jpeg in frames], wav
