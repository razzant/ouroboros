"""Selection, evidence and audio boundaries of a local video window."""
import io
import json
import re
import shutil
import subprocess
import wave
from pathlib import Path

import pytest

from ouroboros.tools import video_window as video


def _decode(path, window):
    return video.decode_window(path, video.parse_window(window))


def _detail(start=0, end=1, fps=4, **options):
    return dict(start_seconds=start, end_seconds=end, fps=fps, **options)


@pytest.mark.parametrize("request_value", [
    # At 0.1 fps these need at most 13 bins, so only the length can reject them.
    _detail(0, 121, 0.1), _detail(0, 120.000001, 0.1), _detail(8.3, 128.300001, 0.1),
])
def test_detail_window_longer_than_120_seconds_is_rejected_by_its_length(request_value):
    with pytest.raises(ValueError, match="longer than 120 seconds"):
        video.parse_window(request_value)


@pytest.mark.parametrize("request_value, reason", [
    (_detail(86399.9, 86400.000001), "86400"),  # one microsecond past the day
    (_detail(8.3, 128.3, 1), "16 frames"), (_detail(0, 120, 0.15), "16 frames"),  # 120 and 18 bins
])
def test_detail_window_limit_and_frame_cap_still_bind(request_value, reason):
    with pytest.raises(ValueError, match=reason):
        video.parse_window(request_value)


def test_exact_120_second_window_is_accepted_in_microseconds():
    for start, end in ((8.3, 128.3), (0, 120), (0.1, 120.1), (8.8, 128.8), (0, 120.0000005)):
        interval, _, _ = video.parse_window(_detail(start, end, 0.1))
        assert interval.end - interval.start == 120 * video._US and interval.count == 12
    # A sub-microsecond float tail rounds onto the limit; a short tail near the day's
    # end is one real bin, never an empty interval.
    assert video.parse_window(_detail(86399.9, 86400, 1))[0].count == 1


@pytest.mark.parametrize("request_value", [
    [], {"url": "external"}, {"fps": 1}, {"audio": 1}, {"width": 768.0}, {"width": 63}, {"width": 1281},
    _detail(False), _detail(end=True), _detail(fps=True), _detail(fps="1"), _detail(fps=float("nan")),
    _detail(end=float("inf")), _detail(-1), _detail(1, 1), _detail(0, 0.0000001), _detail(fps=0.009),
    _detail(0, 0.1, 121), _detail(0, 4.1, 4),
])
def test_invalid_window_never_opens_media(monkeypatch, request_value):
    monkeypatch.setattr(video.media, "_resolve_ffmpeg", lambda: pytest.fail("unexpected decode"))
    with pytest.raises(ValueError):
        _decode(Path("unused"), request_value)


def _tools(monkeypatch, reply):
    monkeypatch.setattr(video.media, "_resolve_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(video.shutil, "which", lambda _: "ffprobe")
    monkeypatch.setattr(video.shell, "_tracked_subprocess_run", reply)


def _probe(duration=2, width=320, height=192):
    return json.dumps({"streams": [{"width": width, "height": height}], "format": {"duration": duration}}).encode()


def test_probe_limits_and_failures_are_local_and_sanitized(monkeypatch):
    path = Path("private.mp4")

    def run(command, **kwargs):
        assert command[0] == "ffprobe" and kwargs["timeout"] > 0
        if response is None:
            raise subprocess.TimeoutExpired(command, 1)
        return subprocess.CompletedProcess(command, int(not response), response, b"private info")

    _tools(monkeypatch, run)
    for response, window in [(None, {}), (b"", {}), (b"private", {}), (b'{}', {}), (_probe(86401), {}),
                             (_probe(width=9000, height=5000), {}), (_probe(601), {"audio": True}),
                             (_probe(0.9), _detail())]:
        with pytest.raises(ValueError) as failure:
            _decode(path, window)
        assert "private" not in str(failure.value)


def test_packet_evidence_must_match_each_jpeg(monkeypatch):
    jpeg = b"\xff\xd8\xff\xd9"
    packet = b"125000 1/1000000 4\n"

    def run(command, **kwargs):
        assert command[command.index("-protocol_whitelist") + 1] == "file"
        assert "concat" not in command[command.index("-format_whitelist") + 1]
        if command[0] == "ffprobe":
            return subprocess.CompletedProcess(command, 0, _probe(), b"")
        assert "-af" not in command
        return subprocess.CompletedProcess(command, 0, payload, stats)

    _tools(monkeypatch, run)
    path = Path("clip.mp4")
    for payload, stats in [(jpeg, b""), (jpeg, b"bad"), (jpeg, b"1000000 1/1000000 4"), (jpeg[:-1], packet),
                           (jpeg, b"125000 1/1000 4"), (jpeg * 2, packet * 2)]:
        with pytest.raises(ValueError):
            _decode(path, _detail())
    payload, stats = jpeg, packet
    note, frames, wav = _decode(path, _detail(fps=16, width=64))
    assert frames == [jpeg] and wav is None and "0.125000" in note and "1/16" in note


def test_ffmpeg_packet_timing_and_wav_on_real_media(tmp_path, monkeypatch):
    """The process witness: real packet boundaries, VFR and late seeking, not just generated argv."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("needs local ffmpeg and ffprobe")
    version = subprocess.check_output([ffmpeg, "-version"], timeout=10)
    if (match := re.search(rb"ffmpeg version n?(\d+)\.", version)) and int(match[1]) < 7:
        pytest.skip("needs FFmpeg 7+")
    monkeypatch.setattr(video.media, "_resolve_ffmpeg", lambda: ffmpeg)
    clip = tmp_path / "sample 24.mp4"
    command = [ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i"]
    subprocess.run([*command, "testsrc2=s=320x192:r=24:d=2", "-f", "lavfi", "-i", "sine=duration=2",
                    "-c:v", "mpeg4", "-threads", "1", "-c:a", "aac", "-t", "2", str(clip)], check=True, timeout=15)
    note, overview, wav = _decode(clip, {})
    assert len(overview) == 4 and wav is None and "0.000000, 0.500000, 1.000000, 1.500000" in note
    _, dense, _ = _decode(clip, _detail(0.5, 1.125, 24))
    note, sparse, wav = _decode(clip, _detail(0.75, 1, 8, audio=True))
    assert len(dense) == 15 and dense[6] != dense[9] and sparse == [dense[6], dense[9]]
    assert "0.750000, 0.875000" in note
    assert len(wav) == 44 + 4000 * 2
    with wave.open(io.BytesIO(wav), "rb") as track:
        assert track.getparams()[:4] == (1, 2, 16000, 4000)
        assert any(track.readframes(4000))

    vfr = tmp_path / "irregular.mp4"
    subprocess.run([*command, "testsrc2=s=160x96:r=20:d=2", "-vf",
                    "select='eq(n,0)+eq(n,21)+eq(n,32)+eq(n,33)+eq(n,35)+eq(n,38)'", "-fps_mode", "passthrough",
                    "-c:v", "mpeg4", "-threads", "1", "-output_ts_offset", "5", str(vfr)], check=True, timeout=15)
    note, frames, _ = _decode(vfr, _detail(1.51, 1.75, 20))
    assert len(frames) == 2 and "1.600000, 1.650000" in note  # not 1.51, nor the frame at the exclusive end
    assert len(_decode(vfr, {})[1]) == 3  # empty quartile
    with pytest.raises(ValueError, match="No video frames"):
        _decode(vfr, _detail(0.1, 0.4, 2))
    with pytest.raises(ValueError, match="audio"):
        _decode(vfr, _detail(1.51, 1.75, 20, audio=True))
