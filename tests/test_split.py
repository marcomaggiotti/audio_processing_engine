"""POST /audio/split and splitting.py: a long file cut by time into parts, nothing decoded."""

import io
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path

import pytest

from audio_processing_engine import splitting
from audio_processing_engine.blueprint import create_app


def encoded(seconds: int, codec: str, fmt: str) -> bytes:
    """A sine tone, encoded by ffmpeg (128 kb/s), as bytes (through a file: MP4 can't be written to a pipe)."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "audio"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"sine=frequency=300:duration={seconds}",
                        "-c:a", codec, "-b:a", "128k", "-f", fmt, str(out)], capture_output=True, check=True)
        return out.read_bytes()


def split(client, audio, name="talk.mp3", **fields):
    form = {**{k: str(v) for k, v in fields.items()}, "file": (io.BytesIO(audio), name)}
    return client.post("/audio/split", data=form, content_type="multipart/form-data")


@pytest.fixture
def client():
    return create_app(api_token="", max_upload_mb=1, max_split_upload_mb=50).test_client()


def parts_of(res):
    z = zipfile.ZipFile(io.BytesIO(res.data))
    manifest = json.loads(z.read("manifest.json"))
    return manifest, {n: z.read(n) for n in z.namelist() if n != "manifest.json"}


def test_an_mp3_is_split_by_length(client):
    audio = encoded(200, "libmp3lame", "mp3")  # ~3.2 MB: over this app's 1 MB for the other operations
    assert client.post("/audio/info", data={"file": (io.BytesIO(audio), "a.mp3")},
                       content_type="multipart/form-data").status_code == 413
    res = split(client, audio, max_seconds=60)
    assert res.status_code == 200 and res.mimetype == "application/zip" and res.headers["X-Parts"] == "4"
    manifest, files = parts_of(res)
    assert manifest["format"] == "mp3" and manifest["duration"] == pytest.approx(200, abs=1)
    assert [p["name"] for p in manifest["parts"]] == ["part-000.mp3", "part-001.mp3", "part-002.mp3", "part-003.mp3"]
    assert sum(p["seconds"] for p in manifest["parts"]) == pytest.approx(200, abs=1)  # nothing lost
    assert all(files[p["name"]][:3] == b"ID3" or files[p["name"]][0] == 0xFF for p in manifest["parts"])


def test_an_m4a_is_split_by_size(client):
    audio = encoded(300, "aac", "ipod")  # ~4.8 MB of M4A
    res = split(client, audio, name="talk.m4a", max_seconds=1500, max_mb=1)
    manifest, files = parts_of(res)
    assert manifest["format"] == "mp4" and len(manifest["parts"]) >= 5
    assert all(p["bytes"] <= 1.2 * 1024 * 1024 for p in manifest["parts"])
    assert all(n.endswith(".m4a") for n in files)


def test_what_split_refuses(client):
    assert split(client, b"<html>not audio</html>").status_code == 415
    assert split(client, encoded(5, "libmp3lame", "mp3"), max_seconds=5).status_code == 400  # under 30 s parts
    assert client.post("/audio/split", data={}, content_type="multipart/form-data").status_code == 400
    small = create_app(api_token="k", max_split_upload_mb=1).test_client()
    assert split(small, encoded(5, "libmp3lame", "mp3")).status_code == 401
    big = encoded(200, "libmp3lame", "mp3")
    res = small.post("/audio/split", data={"file": (io.BytesIO(big), "a.mp3")}, content_type="multipart/form-data",
                     headers={"X-API-Key": "k"})
    assert res.status_code == 413 and "1 MB" in res.json["error"]


def test_part_seconds():
    assert splitting.part_seconds(None, 0, 1500, 40 << 20) == 1500
    assert splitting.part_seconds(3600, 100 << 20, 1500, 40 << 20) == pytest.approx(3600 * 0.4 * 0.95)
    assert splitting.part_seconds(3600, 10 << 30, 1500, 40 << 20) == splitting.MIN_PART_SECONDS
