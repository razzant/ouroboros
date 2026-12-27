"""The frames, sound and clip that extract_video_frames writes and their source coordinates."""
import hashlib
import json
import re
import shutil
import subprocess
import wave
from array import array
from pathlib import Path

import pytest
from PIL import Image

from ouroboros.tools import media
from ouroboros.tools import video_window as video
from ouroboros.tools.registry import ToolRegistry
from ouroboros.tools.view_media import cut_source


def _probe(duration=2, width=320, height=192):
    return json.dumps({"streams": [{"codec_type": "video", "width": width, "height": height}],
                       "format": {"duration": duration}}).encode()


@pytest.fixture(scope="module")
def ffmpeg():
    binary = shutil.which("ffmpeg")
    if not binary or not shutil.which("ffprobe"):
        pytest.skip("needs local ffmpeg and ffprobe")
    version = subprocess.check_output([binary, "-version"], timeout=10)
    if (match := re.search(rb"ffmpeg version n?(\d+)\.", version)) and int(match[1]) < 7:
        pytest.skip("needs FFmpeg 7+")
    return binary


_JPEG = b"\xff\xd8\xff\xd9"


def _sha256(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


@pytest.fixture
def cut(tmp_path, monkeypatch):
    """The registered tool over one workspace: its typed result, its facts and the files it wrote by their kind, each
    with the digest of the bytes it holds."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    registry = ToolRegistry(repo_dir=workspace, drive_root=tmp_path / "data")
    ctx = registry._ctx
    ctx.task_id, ctx.messages = "cut", []

    def call(path, **asked):
        result = registry.execute_result("extract_video_frames", {"path": str(path), **asked})
        facts = result.meta.get("media_cut") or {}
        call.files = [Path(line) for line in result.text.split("\n\n", 1)[0].splitlines()[1:]] if facts else []
        rows = [row for row in (*facts.get("frames", ()), facts.get("sound_file"), facts.get("clip_file")) if row]
        assert [file.name for file in call.files] == [row["file"] for row in rows], result.text
        assert [row["sha256"] for row in rows] == [_sha256(file) for file in call.files], result.text
        ctx.messages.append({"role": "tool", "content": result.text})
        return result, facts

    call.workspace = workspace
    call.ctx = ctx
    call.use = lambda binary: monkeypatch.setattr(media, "_resolve_ffmpeg", lambda: binary)
    return call


@pytest.fixture(scope="module")
def recordings(tmp_path_factory, ffmpeg):
    """Synthetic recordings with known events, made once by encoders every build has."""
    folder = tmp_path_factory.mktemp("recordings")

    def make(name, *arguments, **options):
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", *arguments, str(folder / name)], check=True, timeout=60,
                       **options)

    def picture(seconds, rate=25, size="160x96"):
        return ["-f", "lavfi", "-i", f"testsrc2=s={size}:r={rate}:d={seconds}"]

    def tone(seconds, sounds="1"):
        return ["-f", "lavfi", "-i", f"aevalsrc='0.5*sin(2*PI*1000*t)*{sounds}':s=16000:d={seconds}"]

    flash = "color=black:s=160x96:r=25:d=10,drawbox=c=white:t=fill:enable='between(t,4.39,4.59)'"
    encoded = ["-c:v", "mpeg4", "-q:v", "3", "-threads", "1"]
    # The AAC coder FFmpeg 9.1 takes by itself never returns from this tone.
    make("flash.mp4", "-f", "lavfi", "-i", flash, *tone(10, "between(t,4.4,4.6)"), *encoded, "-c:a", "aac",
         "-aac_coder", "fast")
    make("late_sound.mov", *picture(4), "-itsoffset", "2", *tone(1), *encoded, "-c:a", "pcm_s16le")
    make("short_picture.mov", *picture(2), *tone(4), *encoded, "-c:a", "pcm_s16le")
    make("sound.wav", *tone(3, "gte(t,1)"))
    # Keyframes four seconds apart in a container without an index: a seek to 6 s opens at the keyframe of 8 s.
    make("stream.ts", *picture(10), "-c:v", "mpeg2video", "-g", "100", "-sc_threshold", "1000000000", "-threads", "1",
         "-output_ts_offset", "3000")
    make("late.mkv", "-copyts", "-i", str(folder / "stream.ts"), "-c", "copy")  # its header says 3011.4 s long
    make("offset.mkv", *picture(4), *encoded, "-output_ts_offset", "0.4")  # its header says 4.4 s long
    # What a browser's recorder leaves: no length in the header, and frames only when the picture changes.
    with (folder / "recorder.mkv").open("wb") as sink:
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", *picture(4, 20), "-vf", "select='eq(n,0)+eq(n,3)+between(n,60,79)'",
                        "-fps_mode", "passthrough", *encoded, "-f", "matroska", "pipe:1"], stdout=sink, check=True, timeout=60)
    (folder / "list.m3u8").write_text("#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXTINF:10,\nstream.ts\n#EXT-X-ENDLIST\n")
    (folder / "list.mp4").write_text("ffconcat version 1.0\nfile flash.mp4\n")
    return folder


def _bright(file):
    with Image.open(file) as picture:
        return sum(picture.convert("L").resize((1, 1)).tobytes()) > 127


def _heard(file):
    """First and last loud moment of a WAV, in its own seconds."""
    with wave.open(str(file), "rb") as track:
        samples = array("h", track.readframes(track.getnframes()))
        loud = [index for index, value in enumerate(samples) if abs(value) > 2000]
        return loud[0] / track.getframerate(), loud[-1] / track.getframerate()


def test_an_event_the_overview_misses_is_found_in_an_interval_with_its_sound_and_clip(cut, recordings):
    """The whole road of any model: look over the recording, look closer, take the interval's sound and its clip. The
    flash and the tone last from 4.4 to 4.6 s; every file says which seconds of the recording it holds."""
    shutil.copy2(recordings / "flash.mp4", cut.workspace)
    result, facts = cut("flash.mp4")
    assert [row["pts_sec"] for row in facts["frames"]] == [0, 2, 4, 6, 8] and not any(map(_bright, cut.files))
    assert (facts["duration_sec"], facts["picture"], facts["sound"], facts["gaps"]) == (10, True, True, [])
    assert "10 s long, picture 160x96, average fps 25, with sound." in result.text
    assert "Nothing between the frames was looked at." in result.text
    assert facts["source_sha256"] == _sha256(recordings / "flash.mp4")
    assert facts["source_path"] == str((cut.workspace / "flash.mp4").resolve())

    result, facts = cut("flash.mp4", start_seconds=4, end_seconds=5, audio=True, clip=True)
    *frames, sound, clip = cut.files
    assert [row["pts_sec"] for row in facts["frames"]] == [4, 4.2, 4.4, 4.6, 4.8]
    assert [_bright(file) for file in frames] == [False, False, True, False, False]
    assert (frames[2].name, sound.name, clip.name) == ("frame_03_pts4.400000s.jpg", "sound_4-5s.wav", "clip_4-5s.mp4")
    assert facts["folder"] == f"video_frames/{sound.parent.name}" and facts["range_sec"] == [4, 5]
    assert facts["sound_file"] == {"file": sound.name, "range_sec": [4, 5], "silent": False, "sha256": _sha256(sound)}
    assert _heard(sound) == pytest.approx((0.4, 0.6), abs=0.02)
    clip_facts = facts["clip_file"]
    assert (clip_facts["file"], clip_facts["range_sec"], clip_facts["frames"], clip_facts["pts_sec"]) == (
        clip.name, [4, 5], 25, [4, 4.96])
    assert clip_facts["sound"] and clip_facts["sha256"] == _sha256(clip)
    assert clip_facts["zero_sec"] == pytest.approx(4, abs=0.02)
    for track in ("picture", "sound"):
        assert clip_facts[f"{track}_range_sec"] == pytest.approx([4, 5], abs=0.03)
    coverage = cut_source(clip)["coverage"]
    [common] = [p for p in coverage.get("pieces", [coverage]) if p["picture"] and p["sound"]]
    picture, sound_range = clip_facts["picture_range_sec"], clip_facts["sound_range_sec"]
    assert [common["from_sec"], common["to_sec"]] == [max(picture[0], sound_range[0]), min(picture[1], sound_range[1])]

    # The clip is a recording of its own: every frame at its own time, the last one too, and the tone in place.
    _, facts = cut(clip, timestamps="0.36 0.4 0.56 0.6 0.96", audio=True)
    assert [row["pts_sec"] for row in facts["frames"]] == [0.36, 0.4, 0.56, 0.6, 0.96]
    assert [_bright(file) for file in cut.files[:5]] == [False, True, True, False, False]
    assert _heard(cut.files[5]) == pytest.approx((0.4, 0.6), abs=0.05)
    source = cut_source(cut.files[1])
    assert source["source_path"] == str((cut.workspace / "flash.mp4").resolve())
    assert source["source_sha256"] == _sha256(recordings / "flash.mp4")
    assert source["coverage"]["times_sec"] == pytest.approx([4.4], abs=0.02)

    result, facts = cut("flash.mp4", timestamps="4.41, 9.99 12 soon")
    assert [(row["asked_sec"], row["pts_sec"]) for row in facts["frames"]] == [(4.41, 4.44)]
    assert facts["gaps"] == ["9.99, 12 s: no frame starts at or after it", "invalid timestamp 'soon'"]
    assert facts["range_sec"] is None
    _, facts = cut("flash.mp4", start_seconds=1, end_seconds=2, max_frames=1, audio=True)
    assert facts["sound_file"]["silent"] is True  # every sample is zero: digital silence, not a threshold


def test_sound_that_starts_late_or_ends_early_is_said_of_the_wav_and_of_the_clip(cut, recordings):
    source = recordings / "late_sound.mov"  # picture 0-4 s, sound only 2-3 s
    cut.workspace.joinpath(source.name).write_bytes(source.read_bytes())
    _, facts = cut(source.name, end_seconds=1, max_frames=1, audio=True, clip=True)
    assert facts["sound"] is True and facts["sound_file"] is None and facts["clip_file"]["sound"] is False
    assert [gap.split(":")[0] for gap in facts["gaps"]] == ["sound 0-1 s"]
    _, facts = cut(source.name, start_seconds=1.5, end_seconds=4, max_frames=1, audio=True, clip=True)
    assert facts["sound_file"] == {"file": "sound_1.5-3s.wav", "range_sec": [1.5, 3], "silent": False,
                                   "sha256": _sha256(cut.files[1])}
    assert _heard(cut.files[1])[0] == pytest.approx(0.5, abs=0.01)  # zeros stand in before the first sample
    assert facts["clip_file"]["sound"] is True and facts["clip_file"]["range_sec"] == [1.5, 4]
    assert facts["clip_file"]["picture_range_sec"] == pytest.approx([1.52, 4], abs=0.05)
    assert facts["clip_file"]["sound_range_sec"] == pytest.approx([1.5, 3], abs=0.05)
    assert facts["gaps"][0] == "the sound ends at 3 s" and facts["gaps"][1].startswith("the clip's sound ends at ")
    pieces = cut_source(cut.files[-1])["coverage"]["pieces"]
    common, picture = pieces[-2:]
    assert common["picture"] and common["sound"] and common["to_sec"] == pytest.approx(3, abs=0.05)
    assert picture["picture"] and not picture["sound"] and picture["to_sec"] == pytest.approx(4, abs=0.05)
    assert picture["from_sec"] == common["to_sec"]


def test_picture_can_end_before_sound(cut, recordings):
    shutil.copy2(recordings / "short_picture.mov", cut.workspace)
    _, facts = cut("short_picture.mov", clip=True, max_frames=2)
    assert facts["clip_file"]["picture_range_sec"] == pytest.approx([0, 2], abs=0.05)
    assert facts["clip_file"]["sound_range_sec"] == pytest.approx([0, 4], abs=0.05)
    common, sound = cut_source(cut.files[-1])["coverage"]["pieces"][-2:]
    assert common["picture"] and common["sound"] and common["to_sec"] == sound["from_sec"]
    assert sound["sound"] and not sound["picture"] and sound["to_sec"] == facts["clip_file"]["sound_range_sec"][1]


def test_a_recording_without_a_picture_gives_its_sound_unasked(cut, recordings):
    shutil.copy2(recordings / "sound.wav", cut.workspace)
    result, facts = cut("sound.wav")
    assert (facts["picture"], facts["frames"], facts["sound_file"]["range_sec"]) == (False, [], [0, 3])
    assert "no picture track" in result.text and "video frame" not in result.text
    assert _heard(cut.files[0])[0] == pytest.approx(1, abs=0.01)
    _, facts = cut("sound.wav", start_seconds=1.25, end_seconds=1.5, clip=True)
    assert [file.name for file in cut.files] == ["sound_1.25-1.5s.wav"] and "no picture track" in facts["gaps"][0]
    _, facts = cut("sound.wav", timestamps="2")  # a moment of a sound: said so, and the sound comes
    assert facts["gaps"] == ["2 s: the recording has no picture track"] and len(cut.files) == 1


def test_sparse_frames_and_an_unstated_length_are_read_from_the_packets(cut, recordings):
    """Frames at 0, 0.15 and from 3 to 3.95 s; the header states no length. The parts without a frame are named, and a
    moment between frames says which later frame it got."""
    shutil.copy2(recordings / "recorder.mkv", cut.workspace)
    result, facts = cut("recorder.mkv", max_frames=8, audio=True)
    assert facts["duration_sec"] == 4 and [row["pts_sec"] for row in facts["frames"]] == [0, 3, 3.5]
    assert facts["empty_sec"] == [[0.5, 3]] and "No frame starts in 0.5-3 s" in result.text
    assert facts["gaps"] == ["sound 0-4 s: the recording has no sound track"]
    result, facts = cut("recorder.mkv", timestamps="1")
    assert facts["frames"][0]["pts_sec"] == 3 and "Asked second -> the next frame's own: 1 -> 3." in result.text


def test_a_seek_that_opens_after_its_target_never_hands_over_a_later_frame(cut, recordings):
    shutil.copy2(recordings / "stream.ts", cut.workspace)
    result, facts = cut("stream.ts", timestamps="6", start_seconds=6.5, end_seconds=6.6, clip=True)
    assert [row["pts_sec"] for row in facts["frames"]] == [6], result.text  # from the start, not from 3000 s
    assert facts["clip_file"]["pts_sec"] == [6.52, 6.56] and facts["duration_sec"] == pytest.approx(10, abs=0.05)
    _, facts = cut("stream.ts", start_seconds=5, end_seconds=7, max_frames=2)
    assert [row["pts_sec"] for row in facts["frames"]] == [5, 6]


def test_a_frame_just_past_the_target_does_not_hide_the_one_at_it(cut, recordings):
    """A seek 40 ms before a keyframe of stream.ts can open at that keyframe, a frame after the one asked for."""
    shutil.copy2(recordings / "stream.ts", cut.workspace)
    _, facts = cut("stream.ts", timestamps="3.96 7.96")
    assert [row["pts_sec"] for row in facts["frames"]] == [3.96, 7.96]
    _, facts = cut("stream.ts", start_seconds=7.96, end_seconds=8.04, max_frames=2)
    assert [row["pts_sec"] for row in facts["frames"]] == [7.96, 8] and facts["empty_sec"] == []


def test_only_a_frame_at_the_target_ends_the_look_for_the_first_one(cut, monkeypatch):
    stamps = {"7960000us": 8_000_000, "0us": 7_960_000, "2000000us": 2_000_000}
    commands = _fake_media(cut, monkeypatch, lambda seek: (0, _packets(stamps[seek])))
    _, facts = cut("any.mp4", timestamps="7.96 2")
    assert [row["pts_sec"] for row in facts["frames"]] == [7.96, 2]
    assert [command[command.index("-ss") + 1] for command in commands if "-stats_mux_pre" in command] == list(stamps)


@pytest.mark.parametrize("name, length", [("late.mkv", 10), ("offset.mkv", 4)])
def test_a_start_after_zero_is_not_taken_for_a_length(cut, recordings, name, length):
    """Matroska states where such a recording ends. Believed, a stream copied in from 3000 s would be looked at through
    its first seconds, and a 0.4 s start would add 0.4 s that hold nothing."""
    shutil.copy2(recordings / name, cut.workspace)
    _, facts = cut(name, max_frames=2)
    assert facts["duration_sec"] == pytest.approx(length, abs=0.05) and facts["gaps"] == []
    assert [row["pts_sec"] for row in facts["frames"]] == pytest.approx([0, length / 2], abs=0.05)


@pytest.mark.parametrize("reading, sound", [
    (subprocess.TimeoutExpired("ffmpeg", 1), None),
    (subprocess.CompletedProcess("ffmpeg", 1, b"", b"Error opening input files: Input/output error"), None),
    (subprocess.CompletedProcess("ffmpeg", 0, b"", b""), False),  # copied, and not a single packet in it
    (subprocess.CompletedProcess("ffmpeg", 0, b"null,0.000000,?\n", b""), True),  # packets, but no stated end
], ids=["out-of-time", "another-failure", "no-packet", "no-end"])
def test_without_ffprobe_a_track_is_missing_only_on_ffmpegs_word(recordings, monkeypatch, reading, sound):
    """imageio-ffmpeg brings no ffprobe: the packets say which tracks there are. A reading that fails otherwise or
    runs out of time says nothing about its track."""
    which, run = shutil.which, video.shell._tracked_subprocess_run
    monkeypatch.setattr(video.shutil, "which", lambda name, *a: None if name == "ffprobe" else which(name, *a))
    deadline = video.time.monotonic() + 60
    alone = video.read_source("ffmpeg", recordings / "offset.mkv", deadline)  # ffmpeg by name: no ffprobe beside it
    assert (alone.duration, alone.picture, alone.sound) == (4 * video._US, True, False)  # "matches no streams"

    def sound_read(command, **options):
        if "0:a:0" not in command or "segment" not in command:
            return run(command, **options)
        if isinstance(reading, Exception):
            raise reading
        return reading

    monkeypatch.setattr(video.shell, "_tracked_subprocess_run", sound_read)
    source = video.read_source("ffmpeg", recordings / "flash.mp4", deadline)
    assert (source.duration, source.picture, source.sound) == (10 * video._US, True, sound)


@pytest.mark.parametrize("name", ["list.m3u8", "list.mp4"])
def test_a_list_of_files_is_never_opened_as_a_recording(cut, recordings, name):
    """The caller's read access was checked for this one file; what a playlist names was not."""
    for source in recordings.iterdir():
        shutil.copy2(source, cut.workspace)
    result, _ = cut(name, timestamps="1")
    assert result.status == "unavailable" and "join a playlist's parts into one file first" in result.text
    assert not list((cut.workspace.parent / "data").rglob("*.jpg"))


def _packets(*stamps):
    return b"".join(b"%d 1/1000000 4\n" % stamp for stamp in stamps)


def _fake_media(cut, monkeypatch, exact):
    """ffprobe says 10 s of picture; ``exact(seek)`` is the exact pass's (exit code, packet rows); the plain one-frame
    command always works. Returns the commands."""
    commands = []

    def run(command, **_):
        commands.append(command)
        if command[0] == "ffprobe":
            return subprocess.CompletedProcess(command, 0, _probe(10), b"")
        failed, rows = exact(command[command.index("-ss") + 1]) if "-stats_mux_pre" in command else (0, b"")
        if command[-1].endswith(".jpg") and not failed:
            Path(command[-1]).write_bytes(_JPEG)
        return subprocess.CompletedProcess(command, failed, b"" if command[-1].endswith(".jpg") or failed else _JPEG, rows)

    cut.use("ffmpeg")
    monkeypatch.setattr(video.shutil, "which", lambda _: "ffprobe")
    monkeypatch.setattr(video.shell, "_tracked_subprocess_run", run)
    (cut.workspace / "any.mp4").write_bytes(b"recording")
    return commands


def test_an_older_ffmpeg_gives_asked_moments_without_claiming_their_time(cut, monkeypatch):
    """Before FFmpeg 7 the exact command is refused. Moments and the whole overview still come, as asked seconds whose
    own time is unknown; of an interval nothing would say that a frame lies inside, so it gives none."""
    _fake_media(cut, monkeypatch, lambda seek: (8, b""))
    result, facts = cut("any.mp4", timestamps="4.4")
    assert facts["frames"] == [{"file": "frame_01_4.4s.jpg", "asked_sec": 4.4, "pts_sec": None,
                                "sha256": hashlib.sha256(_JPEG).hexdigest()}]
    assert "its own time is unknown" in result.text and "really starts" not in result.text
    _, facts = cut("any.mp4")
    assert [(row["asked_sec"], row["pts_sec"]) for row in facts["frames"]] == [(at, None) for at in (0, 2, 4, 6, 8)]
    stills = [cut_source(file)["coverage"] for file in cut.files]  # equal bytes and no time: five files still
    assert all(still["times_sec"] == [None] for still in stills) and len({still["output"] for still in stills}) == 5
    result, _ = cut("any.mp4", start_seconds=4, end_seconds=5)
    assert result.status == "unavailable" and "Moments named in timestamps can still be cut" in result.text


def test_a_moment_ffmpeg_stops_at_stays_untimed_beside_exact_ones(cut, monkeypatch):
    _fake_media(cut, monkeypatch, lambda seek: (1, b"") if seek == "5000000us" else (0, _packets(1_000_000)))
    result, facts = cut("any.mp4", timestamps="1 5")
    assert [row["pts_sec"] for row in facts["frames"]] == [1, None] and facts["duration_sec"] == 10
    assert "pts is its own time" in result.text and "its own time is unknown" in result.text


def test_a_frame_whose_time_fails_the_check_is_refused_not_cut_less_exactly(cut, monkeypatch):
    """Rows outside the asked time are wrong data, never an old build: the plain command must not answer for them."""
    commands = _fake_media(cut, monkeypatch, lambda seek: (0, _packets(500_000)))
    result, _ = cut("any.mp4", timestamps="1")
    assert result.status == "unavailable" and "Invalid JPEG or presentation timestamp" in result.text
    assert all("-stats_mux_pre" in command for command in commands if command[0] == "ffmpeg")
    assert not list((cut.workspace.parent / "data").rglob("*.jpg"))


def test_encoder_size_target_is_not_the_inline_clip_limit(cut, monkeypatch):
    from ouroboros.tools.vision_media import MEDIA_MAX_BYTES

    _fake_media(cut, monkeypatch, lambda _: (0, _packets(0)))
    run = video.shell._tracked_subprocess_run

    def oversized(command, **kwargs):
        if command[-1].endswith(".mp4"):
            with Path(command[-1]).open("wb") as out:
                out.truncate(MEDIA_MAX_BYTES + 1)
            return subprocess.CompletedProcess(command, 0, b"", b"v 0 1/1000000\n")
        return run(command, **kwargs)

    monkeypatch.setattr(video.shell, "_tracked_subprocess_run", oversized)
    reply, facts = cut("any.mp4", timestamps="0", clip=True)
    assert facts["clip_file"] is None and "inline limit" in reply.text
    assert facts["frames"] and not list(cut.files[0].parent.glob("*.mp4"))


def test_each_cut_has_its_own_time_and_frame_limit(cut, monkeypatch):
    _fake_media(cut, monkeypatch, lambda seek: (0, _packets(int(seek[:-2]))))
    probes = []

    def synthetic_source(*_args):
        return video.Source(duration=650 * video._US, picture=True, sound=True)

    def track(_ffmpeg, _path, span, _deadline):
        probes.append((span.end - span.start) / video._US)
        raise ValueError("synthetic stop")

    def clip(_ffmpeg, _path, start, stop, _out, _deadline):
        probes.append((stop - start) / video._US)
        raise ValueError("synthetic stop")

    monkeypatch.setattr(video, "read_source", synthetic_source)
    monkeypatch.setattr(video, "_audio", track)
    monkeypatch.setattr(video, "_clip", clip)
    _, facts = cut("any.mp4", timestamps=" ".join(str(at) for at in range(17)), max_frames=30,
                   start_seconds=8.3, end_seconds=650, audio=True, clip=True)
    assert len(facts["frames"]) == 16 and "past max_frames=16" in facts["gaps"][0]
    assert probes == [600, 120]


@pytest.mark.parametrize("bounds", [
    {"start_seconds": -1}, {"start_seconds": True}, {"start_seconds": "4"}, {"end_seconds": float("nan")},
    {"start_seconds": 1e300}, {"end_seconds": 0}, {"start_seconds": 5, "end_seconds": 5},
])
def test_bounds_that_name_no_interval_are_refused_before_anything_runs(cut, monkeypatch, bounds):
    commands = _fake_media(cut, monkeypatch, lambda seek: (0, b""))
    result, _ = cut("any.mp4", **bounds)
    assert "TOOL_ARG_ERROR" in result.text and not commands


def test_every_pass_reads_the_bytes_the_digest_names(cut, monkeypatch):
    """A screen recording still being written, or a file replaced meanwhile: the reply is about one state of it."""
    commands = _fake_media(cut, monkeypatch, lambda seek: (0, _packets(int(seek[:-2]))))
    original, seen, run = cut.workspace / "any.mp4", [], video.shell._tracked_subprocess_run

    def replaced(command, **options):
        original.write_bytes(b"something else")
        seen.append(Path(command[command.index("-i") + 1]).read_bytes())
        return run(command, **options)

    monkeypatch.setattr(video.shell, "_tracked_subprocess_run", replaced)
    _, facts = cut("any.mp4", timestamps="1 2")
    assert seen == [b"recording"] * 3 and facts["source_sha256"] == hashlib.sha256(b"recording").hexdigest()
    assert not any(Path(command[command.index("-i") + 1]).exists() for command in commands)
