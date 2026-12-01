"""Splitting a long recording into parts by time, for files too big to handle whole.

Unlike the pydub operations (operations.py), nothing is decoded: ffmpeg's segment muxer copies the audio stream into
parts of at most `max_seconds`, so a file of any length is split with little memory and no quality lost. Each part is
also kept under `max_bytes`: the part length is worked out from the file's bit rate, and if a part still comes out
too big (a variable bit rate peak) the file is split again with parts half as long.

    split_file(src, out_dir, fmt, max_seconds, max_bytes) -> (duration, [part paths])
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from audio_processing_engine.errors import AudioProcessingError

# The container each detected format is written in, with its file extension.
EXTENSIONS = {"mp3": "mp3", "mp4": "m4a", "ogg": "ogg", "wav": "wav", "flac": "flac", "webm": "webm"}
MIN_PART_SECONDS = 30.0


def probe_duration(src: str | Path) -> float | None:
    """The file's length from its header (ffprobe: nothing decoded), or None."""
    proc = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(src)],
                          capture_output=True, text=True, check=False)
    try:
        return float(json.loads(proc.stdout or "{}")["format"]["duration"])
    except (KeyError, TypeError, ValueError):
        return None


def part_seconds(duration: float | None, size: int, max_seconds: float, max_bytes: int) -> float:
    """How long each part is: at most `max_seconds`, and short enough that it stays under `max_bytes`."""
    if not duration or size <= 0:
        return max_seconds
    by_size = duration * max_bytes / size * 0.95  # a margin: bit rates vary along a file
    return max(MIN_PART_SECONDS, min(max_seconds, by_size))


def _segment(src: Path, out_dir: Path, ext: str, seconds: float) -> list[Path]:
    for old in out_dir.glob(f"part-*.{ext}"):
        old.unlink()
    muxer = {"m4a": ["-segment_format", "mp4"], "webm": ["-segment_format", "webm"]}.get(ext, [])
    proc = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(src), "-map", "0:a:0",
                           "-c", "copy", "-f", "segment", "-segment_time", f"{seconds:.3f}", "-reset_timestamps", "1",
                           *muxer, str(out_dir / f"part-%03d.{ext}")], capture_output=True, text=True, check=False)
    parts = sorted(p for p in out_dir.glob(f"part-*.{ext}") if p.stat().st_size > 0)
    if proc.returncode != 0 or not parts:
        error = (proc.stderr or "").strip().splitlines()[-1:] or ["ffmpeg failed"]
        raise AudioProcessingError(f"Could not split the audio: {error[0]}")
    return parts


def split_file(src: str | Path, out_dir: str | Path, fmt: str, max_seconds: float,
               max_bytes: int) -> tuple[float | None, list[Path]]:
    """Split `src` (detected format `fmt`) into parts in `out_dir`: each at most `max_seconds` and `max_bytes`
    (a part over 1.2x `max_bytes` makes the parts half as long, down to MIN_PART_SECONDS). Returns the duration
    and the parts, in order."""
    src, out_dir = Path(src), Path(out_dir)
    if max_seconds < MIN_PART_SECONDS:
        raise ValueError(f"'max_seconds' must be at least {MIN_PART_SECONDS:g}")
    if max_bytes < 1024 * 1024:
        raise ValueError("'max_mb' must be at least 1")
    ext = EXTENSIONS.get(fmt)
    if ext is None:
        raise AudioProcessingError(f"Can't split {fmt} audio")
    out_dir.mkdir(parents=True, exist_ok=True)
    duration = probe_duration(src)
    seconds = part_seconds(duration, src.stat().st_size, max_seconds, max_bytes)
    parts = _segment(src, out_dir, ext, seconds)
    while any(p.stat().st_size > max_bytes * 1.2 for p in parts) and seconds / 2 >= MIN_PART_SECONDS:
        seconds /= 2
        parts = _segment(src, out_dir, ext, seconds)
    return duration, parts
