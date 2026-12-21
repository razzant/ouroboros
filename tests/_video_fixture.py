"""The existing small, playable MP4 for mocked generation and recovery."""
from pathlib import Path

MP4 = (Path(__file__).parent / "fixtures/media-recovery.mp4").read_bytes()
