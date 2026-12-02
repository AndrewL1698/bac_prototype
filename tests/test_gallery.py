"""Phase 24.1a acceptance: My montages (spec 24 sections 6.1 and 9), with the pipeline stubbed.

The gallery tests run anywhere. The app tests launch the Gradio app in this process and drive it with
gradio_client; they need gradio and FFmpeg (for a tiny real preview video) but no GPU.
"""

from __future__ import annotations

import os
import secrets
import shutil
import socket
import subprocess
import threading
import wave
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import have_ffmpeg
from montage import cache, paths
from montage.types import UserError


@pytest.fixture
def stub_pipeline(fresh_root, tmp_path, monkeypatch):
    """generate/recut/export write a real session, EDL and run folder without touching models or media."""
    from PIL import Image

    from montage import pipeline
    from montage.director.rules import plan_from_rules
    from montage.types import EDL, Candidate, Excerpt, RunResult, Shot, ShotScores

    thumb = tmp_path / "thumb.jpg"
    Image.new("RGB", (32, 18), (200, 30, 30)).save(thumb)
    cands = [Candidate(id=f"a00{i}", asset_id=f"a00{i}", kind="photo", thumb_path=str(thumb)) for i in range(2)]
    preview = tmp_path / "preview.mp4"
    if have_ffmpeg():
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=64x36:d=1", "-pix_fmt", "yuv420p",
                        str(preview)], check=True)
    else:
        preview.write_bytes(b"not a video")

    def cut(s):
        run_id = paths.new_run_id()
        plan = plan_from_rules(s.notes_history[-1] if s.notes_history else "")
        scores = ShotScores(importance=0, mood=0, director=0, unary_total=0, pairwise_in=0)
        shots = [Shot(slot_idx=i, start=2.0 * i, end=2.0 * (i + 1), frame_start=60 * i, frame_end=60 * (i + 1),
                      candidate_id=c.id, asset_id=c.asset_id, kind="photo", src_in=None, src_out=None,
                      framing="native", kenburns=None, scores=scores, reason="stub") for i, c in enumerate(cands)]
        edl = EDL(run_id=run_id, created=datetime.now(), system="full", seed=0, fps=30, width=64, height=36,
                  song_hash="x", excerpt=Excerpt(song_start=0, song_end=4, fade_out=1), plan=plan, shots=shots,
                  total_cost=0)
        rd = paths.run_dir(run_id)
        paths.atomic_write(rd / "edl.json", edl.model_dump_json())
        cache.write_json(rd / "meta.json", {"session_id": s.session_id, "song_path": s.song_path})
        shutil.copy(preview, rd / "preview.mp4")
        s.plan_history.append(plan)
        s.runs.append(run_id)
        pipeline.save_session(s)
        res = RunResult(run_id=run_id, edl_path=str(rd / "edl.json"), video_path=str(rd / "preview.mp4"),
                        preview=True, editor_note="stub note", timings={}, fallbacks=[])
        paths.atomic_write(rd / "result.json", res.model_dump_json())
        return res

    def generate(media_paths, song_path, brief, **_):
        s = pipeline.Session(session_id=f"test_{secrets.token_hex(4)}", media_paths=list(media_paths),
                             song_path=song_path, asset_ids=[c.asset_id for c in cands], song_hash="x")
        return cut(s)

    def recut(session_id, note=None, **_):
        s = pipeline.load_session(session_id)
        if note:
            s.notes_history.append(note)
        return cut(s)

    def export(run_id, **_):
        return str(shutil.copy(preview, paths.run_dir(run_id) / "video.mp4"))

    for name, fn in (("generate", generate), ("recut", recut), ("export", export)):
        monkeypatch.setattr(pipeline, name, fn)
    monkeypatch.setattr(pipeline, "state", lambda s, progress=None: SimpleNamespace(
        media=SimpleNamespace(candidates=cands), music=SimpleNamespace(tempo=120.0)))
    return pipeline


def _wav(path, seconds=1):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\0\0" * 8000 * seconds)
    return str(path)


def _files(folder, names):
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        (folder / n).write_bytes(n.encode())
    return [str(folder / n) for n in names]


# ---------- the gallery store ----------

def test_keep_upload(fresh_root, tmp_path):
    from montage.app import gallery
    a = _files(tmp_path / "in", ["IMG_0001.jpg"])[0]
    os.utime(a, (1_000_000, 1_000_000))
    kept = gallery.keep_upload(a)
    assert Path(kept).parent.parent == gallery.uploads_dir() and Path(kept).name == "IMG_0001.jpg"
    assert os.path.getmtime(kept) == 1_000_000  # undated photos are ordered by file time, then by name
    twin = tmp_path / "other" / "copy.jpg"
    twin.parent.mkdir()
    shutil.copy(a, twin)
    assert gallery.keep_upload(str(twin)) == kept  # the same bytes are stored once
    assert gallery.keep_upload(kept) == kept
    demo = _files(fresh_root / "demo" / "songs", ["s.wav"])[0]
    assert gallery.keep_upload(demo) == demo


def test_youtube_song_stays_in_its_cache(fresh_root, tmp_path):
    """CLAUDE.md section 11: fetched audio stays in cache/youtube_audio/; the montage points at it, no copy."""
    from montage.app import gallery
    from montage.songpick import youtube
    cached = youtube.audio_path("abcdefghijk")
    cached.write_bytes(b"song bytes")
    played = _files(tmp_path / "gradio", ["abcdefghijk.m4a"])[0]  # Gradio's own copy of what the player played
    Path(played).write_bytes(b"song bytes")
    assert gallery.keep_upload(played) == str(cached)
    assert not gallery.uploads_dir().exists()
    Path(played).write_bytes(b"other bytes")  # same name, other content: an ordinary upload
    assert gallery.keep_upload(played).startswith(str(gallery.uploads_dir()))


def test_save_recut_export_regenerate_rename(stub_pipeline, tmp_path):
    from montage.app import gallery
    pipeline = stub_pipeline
    res = pipeline.generate(_files(tmp_path / "m", ["a.jpg", "b.jpg"]), str(tmp_path / "Summer Song.wav"), "warm")
    m = gallery.save_new(res.run_id, "warm")
    [tile] = gallery.listing()
    assert tile["id"] == m.id and tile["song"] == "Summer Song" and tile["title"].startswith("Summer Song · ")
    assert tile["length_s"] == 4.0 and tile["cover"].endswith("cover.jpg") and not tile["exported"]
    assert tile["date"].endswith("+00:00")  # UTC; the dashboard shows the viewer's time zone

    rec = pipeline.recut(m.session_ids[0], note="faster")
    gallery.follow(m.id, rec.run_id)
    gallery.mark_exported(m.id, rec.run_id)
    assert gallery.get(m.id).latest_run == rec.run_id
    assert gallery.listing()[0]["exported"] and gallery.listing()[0]["video"].endswith("video.mp4")
    rec2 = pipeline.recut(m.session_ids[0])
    gallery.follow(m.id, rec2.run_id)
    assert not gallery.listing()[0]["exported"]  # the badge clears after a new cut

    regen = pipeline.generate(m.media_paths, str(tmp_path / "Other.wav"), "calm")
    m2 = gallery.follow(m.id, regen.run_id, brief="calm")
    assert len(gallery.listing()) == 1 and len(m2.session_ids) == 2
    assert (m2.brief, gallery.listing()[0]["song"]) == ("calm", "Other")

    gallery.rename(m.id, "  Beach   week ")
    assert gallery.get(m.id).title == "Beach week"
    with pytest.raises(UserError):
        gallery.rename(m.id, " ")
    assert gallery.follow("gone", rec.run_id) is None


def test_rows_saved_without_a_time_zone_still_load(stub_pipeline, tmp_path):
    from montage.app import gallery
    m = gallery.save_new(stub_pipeline.generate([], str(tmp_path / "s.wav"), "").run_id, "")
    old = {**m.model_dump(mode="json"), "id": "old", "created": "2026-12-01T10:00:00", "updated": "2026-12-01T10:00:00"}
    cache.write_json(gallery._store(), [*cache.read_json(gallery._store()), old])
    assert [t["id"] for t in gallery.listing()] == [m.id, "old"]
    assert gallery.get("old").updated.tzinfo is not None


def test_follow_does_slow_work_outside_the_lock(stub_pipeline, tmp_path, monkeypatch):
    """Reading a cut may rebuild its session (minutes after a recycle); list, rename and delete must not wait."""
    from montage.app import gallery
    pipeline = stub_pipeline
    m = gallery.save_new(pipeline.generate([], str(tmp_path / "s.wav"), "").run_id, "")
    rec = pipeline.recut(m.session_ids[0])
    busy, done = threading.Event(), threading.Event()
    fast_state = pipeline.state

    def slow_state(s, progress=None):
        busy.set()
        done.wait(10)
        return fast_state(s)

    monkeypatch.setattr(pipeline, "state", slow_state)
    t = threading.Thread(target=gallery.follow, args=(m.id, rec.run_id))
    t.start()
    assert busy.wait(5) and not gallery._lock.locked()
    gallery.rename(m.id, "Renamed while recutting")
    done.set()
    t.join(5)
    m = gallery.get(m.id)
    assert (m.latest_run, m.title) == (rec.run_id, "Renamed while recutting")  # neither change is lost


def test_delete_keeps_shared_uploads_and_demo(stub_pipeline, fresh_root, tmp_path):
    from montage.app import gallery
    pipeline = stub_pipeline
    shared, only_a, only_b = (gallery.keep_upload(p) for p in _files(tmp_path / "in", ["s.jpg", "a.jpg", "b.jpg"]))
    song = _files(fresh_root / "demo" / "songs", ["demo.wav"])[0]
    a = gallery.save_new(pipeline.generate([shared, only_a], song, "").run_id, "")
    b = gallery.save_new(pipeline.generate([shared, only_b], song, "").run_id, "")
    rec = pipeline.recut(a.session_ids[0])
    gallery.follow(a.id, rec.run_id)
    a_runs = pipeline.load_session(a.session_ids[0]).runs

    gallery.delete(a.id)
    assert [t["id"] for t in gallery.listing()] == [b.id]
    assert not any((fresh_root / "runs" / r).exists() for r in a_runs)
    assert not (paths.sessions_dir() / f"{a.session_ids[0]}.json").exists()
    assert os.path.exists(shared) and os.path.exists(only_b) and not os.path.exists(only_a)
    assert os.path.exists(song)  # demo media is never deleted
    with pytest.raises(UserError):
        gallery.delete(a.id)


# ---------- the app's endpoints ----------

@pytest.fixture
def launch(stub_pipeline):
    """launch(locked=False, auth=None) -> url of an in-process app on a free port."""
    pytest.importorskip("gradio")
    if not have_ffmpeg():
        pytest.skip("needs FFmpeg for the stub preview video")
    from montage.app.gradio_app import build_app, served_paths
    demos = []

    def start(locked=False, auth=None):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        demo = build_app(locked=locked)
        demo.queue(default_concurrency_limit=1)
        allowed, blocked = served_paths()
        demo.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True,
                    allowed_paths=allowed, blocked_paths=blocked, auth=auth)
        demos.append(demo)
        return f"http://127.0.0.1:{port}"

    yield start
    for d in demos:
        d.close()


@pytest.fixture
def uploads(tmp_path):
    from gradio_client import handle_file
    media = _files(tmp_path / "upload", [f"IMG_{i:04d}.jpg" for i in range(3)])
    return [handle_file(p) for p in media], handle_file(_wav(tmp_path / "upload" / "Road Trip.wav"))


def _generate(client, uploads, brief="warm", api="/generate"):
    files, song = uploads
    return client.predict(files, "", song, "", brief, 0, 0, "", False, "full", api_name=api)


def test_generate_saves_and_lab_does_not(launch, uploads, stub_pipeline):
    from gradio_client import Client

    from montage.app import gallery
    client = Client(launch(), verbose=False)
    out = _generate(client, uploads)
    assert out[0] and "shots" in out[1]  # the generate contract still leads
    [tile] = client.predict(api_name="/list_montages")
    assert out[-1] == tile["id"] and tile["song"] == "Road Trip"
    s = stub_pipeline.session_for_run(gallery.get(tile["id"]).latest_run)
    assert all(p.startswith(str(gallery.uploads_dir())) for p in [*s.media_paths, s.song_path])
    assert sorted(os.path.basename(p) for p in s.media_paths) == ["IMG_0000.jpg", "IMG_0001.jpg", "IMG_0002.jpg"]

    _generate(client, uploads, api="/lab_generate")
    assert len(client.predict(api_name="/list_montages")) == 1
    _generate(client, uploads)  # same files again: a second montage, uploads stored once
    assert len(client.predict(api_name="/list_montages")) == 2
    assert len(list(gallery.uploads_dir().iterdir())) == 4


def test_open_after_recycle_recut_export(launch, uploads, stub_pipeline):
    from gradio_client import Client

    from montage.app import gallery
    url = launch()
    mid = _generate(Client(url, verbose=False), uploads, brief="sunset")[-1]
    first = gallery.get(mid).latest_run
    stub_pipeline._states.clear()  # a recycled runtime: nothing in memory, a new browser session
    client = Client(url, verbose=False)
    out = client.predict(mid, api_name="/open_montage")
    assert out[0] and out[-3:] == ("Road Trip", "sunset", gallery.get(mid).title)
    client.predict("faster", api_name="/recut")  # uses the session open_montage set
    assert gallery.get(mid).latest_run != first
    client.predict(api_name="/export")
    assert client.predict(api_name="/list_montages")[0]["exported"]


def test_regenerate_rename_delete(launch, uploads, stub_pipeline, tmp_path):
    from gradio_client import Client, handle_file

    from montage.app import gallery
    client = Client(launch(), verbose=False)
    mid = _generate(client, uploads)[-1]
    new_song = _wav(tmp_path / "upload" / "Calm.wav", seconds=2)
    out = client.predict(mid, handle_file(new_song), "", "calm", api_name="/regenerate")
    assert out[-3:-1] == ("Calm", "calm")
    assert len(gallery.get(mid).session_ids) == 2 and len(client.predict(api_name="/list_montages")) == 1
    assert client.predict(mid, "Beach week", api_name="/rename_montage")[0]["title"] == "Beach week"
    assert client.predict(mid, api_name="/delete_montage") == []
    assert not any(gallery.uploads_dir().iterdir())  # both songs and the photos


def test_locked_share_link_refuses(launch, uploads):
    from gradio_client import Client
    client = Client(launch(locked=True), verbose=False)
    mid = _generate(client, uploads)[-1]  # still saves
    for args, api in (((), "/list_montages"), ((mid,), "/open_montage")):
        with pytest.raises(Exception, match="APP_PASSWORD"):
            client.predict(*args, api_name=api)


def test_password(launch):
    from gradio_client import Client
    pw = secrets.token_urlsafe(12)  # throwaway credential for this local test app
    url = launch(auth=("montage", pw))
    with pytest.raises(Exception):
        Client(url, verbose=False)
    assert Client(url, auth=("montage", pw), verbose=False).predict(api_name="/list_montages") == []
