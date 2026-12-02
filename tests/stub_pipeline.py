"""A stand-in for montage.pipeline's generate/recut/export/state: real sessions, EDLs and run folders, no models.

The app tests use it (tests/test_gallery.py, tests/test_web_api.py, tests/test_e2e_react.py), and so does
scripts/dev_ui.py, which runs the whole app on a laptop with no GPU. A cut uses every shot except the removed ones;
with `big` (dev_ui) the thumbnails are synthetic landscapes and the preview a slideshow of them, otherwise tiny.
"""

from __future__ import annotations

import secrets
import shutil
import subprocess
import time
from datetime import datetime
from types import SimpleNamespace
from typing import Callable

from montage import cache, paths

# synthetic scenes (sky, sun, hills, ground) so prints and covers look like photos; nothing here is real media
SCENES = [((255, 170, 110), (90, 60, 120), (50, 40, 60)), ((140, 200, 240), (60, 130, 200), (70, 120, 60)),
          ((250, 220, 150), (240, 140, 80), (120, 80, 50)), ((30, 40, 80), (90, 70, 140), (20, 25, 40)),
          ((200, 230, 250), (150, 190, 220), (230, 230, 225)), ((250, 200, 170), (230, 110, 120), (60, 90, 90)),
          ((170, 220, 210), (60, 150, 170), (210, 190, 140)), ((120, 130, 140), (70, 80, 95), (55, 60, 50))]


def scene(i: int, size: tuple[int, int]):
    """A synthetic landscape: vertical sky gradient, a sun, two hill lines, a ground band."""
    from PIL import Image, ImageDraw
    top, low, ground = SCENES[i % len(SCENES)]
    w, h = size
    img = Image.new("RGB", size)
    d = ImageDraw.Draw(img)
    for y in range(h):
        t = y / max(1, h - 1)
        d.line([(0, y), (w, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(top, low)))
    r, cx = h // 7, w * (0.2 + 0.6 * ((i * 37) % 10) / 10)
    d.ellipse([cx - r, h * 0.35 - r, cx + r, h * 0.35 + r], fill=(255, 240, 210))
    for k, shade in ((0, 0.75), (1, 0.55)):
        base = h * (0.62 + 0.1 * k)
        pts = [(x, base - h * 0.08 * (1 + ((x * (i + 3) // max(1, w // 7)) % 3))) for x in range(0, w + w // 7, w // 7)]
        d.polygon([(0, h), *pts, (w, h)], fill=tuple(int(c * shade) for c in ground))
    return img


def _thumbs(n: int, size: tuple[int, int]) -> list[str]:
    """Storyboard thumbnails where the real ones live (served by the app: gradio_app.served_paths)."""
    out = []
    for i in range(n):
        p = paths.scratch_dir("thumbs") / f"stub_{i:02d}.jpg"
        scene(i, size).save(p, quality=88)
        out.append(str(p))
    return out


def _preview(path, thumbs: list[str] | None, seconds: int, size: str) -> None:
    """The preview: a slideshow of the thumbnails (2 s each) when `thumbs`, else a short test pattern."""
    if not shutil.which("ffmpeg"):
        path.write_bytes(b"not a video")
        return
    if thumbs:
        listing = path.with_suffix(".txt")
        listing.write_text("".join(f"file '{t}'\nduration 2\n" for t in thumbs) + f"file '{thumbs[-1]}'\n")
        src = ["-f", "concat", "-safe", "0", "-i", str(listing), "-vf", f"scale={size.replace('x', ':')},fps=24"]
    else:
        src = ["-f", "lavfi", "-i", f"testsrc2=s={size}:d={seconds}:r=24"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", *src, "-pix_fmt", "yuv420p", str(path)], check=True)


def install(setattr: Callable, work_dir, n_shots: int = 2, delay: float = 0.0, big: bool = False):
    """Replace the pipeline's slow functions (via `setattr`, e.g. monkeypatch.setattr). `delay` seconds per run, with
    progress, so a UI can be looked at while it waits; `big` makes thumbnails and the preview large enough to see."""
    from montage import pipeline
    from montage.director.rules import plan_from_rules
    from montage.types import EDL, Candidate, Excerpt, RunResult, Shot, ShotScores

    thumbs = _thumbs(n_shots, (320, 180) if big else (32, 18))
    cands = [Candidate(id=f"a{i:03d}", asset_id=f"a{i:03d}", kind="photo", thumb_path=t) for i, t in enumerate(thumbs)]
    preview = work_dir / "preview.mp4"
    _preview(preview, thumbs if big else None, 1, "640x360" if big else "64x36")

    def wait(progress, steps=("reading your photos", "finding the beats", "planning the cut", "rendering")):
        for i, msg in enumerate(steps):
            if progress:
                progress(i / len(steps), msg)
            time.sleep(delay / len(steps))

    def cut(s, progress=None):
        wait(progress)
        run_id = paths.new_run_id()
        plan = plan_from_rules(s.notes_history[-1] if s.notes_history else "")
        scores = ShotScores(importance=0, mood=0, director=0, unary_total=0, pairwise_in=0)
        used = [c for c in cands if c.id not in s.excluded]
        shots = [Shot(slot_idx=i, start=2.0 * i, end=2.0 * (i + 1), frame_start=60 * i, frame_end=60 * (i + 1),
                      candidate_id=c.id, asset_id=c.asset_id, kind="photo", src_in=None, src_out=None,
                      framing="native", kenburns=None, scores=scores,
                      reason="kept by you" if c.id in s.pins else "stub: a bright, sharp photo for this beat")
                 for i, c in enumerate(used)]
        edl = EDL(run_id=run_id, created=datetime.now(), system="full", seed=0, fps=30, width=64, height=36,
                  song_hash="x", excerpt=Excerpt(song_start=0, song_end=2 * len(used), fade_out=1), plan=plan,
                  shots=shots, total_cost=0)
        rd = paths.run_dir(run_id)
        paths.atomic_write(rd / "edl.json", edl.model_dump_json())
        cache.write_json(rd / "meta.json", {"session_id": s.session_id, "song_path": s.song_path})
        shutil.copy(preview, rd / "preview.mp4")
        s.plan_history.append(plan)
        s.runs.append(run_id)
        pipeline.save_session(s)
        res = RunResult(run_id=run_id, edl_path=str(rd / "edl.json"), video_path=str(rd / "preview.mp4"),
                        preview=True, editor_note="Stub cut: the pipeline is stubbed, so the photos are "
                                                  "drawn landscapes and the music is silent.", timings={}, fallbacks=[])
        paths.atomic_write(rd / "result.json", res.model_dump_json())
        return res

    def generate(media_paths, song_path, brief, progress=None, **_):
        s = pipeline.Session(session_id=f"test_{secrets.token_hex(4)}", media_paths=list(media_paths),
                             song_path=song_path, asset_ids=[c.asset_id for c in cands], song_hash="x")
        return cut(s, progress)

    def recut(session_id, note=None, pins=None, excluded=None, progress=None, **_):
        s = pipeline.load_session(session_id)
        if note:
            s.notes_history.append(note)
        if pins is not None:
            s.pins = list(pins)
        if excluded is not None:
            s.excluded = list(excluded)
        return cut(s, progress)

    def export(run_id, progress=None, **_):
        wait(progress, ("rendering 1080p",))
        return str(shutil.copy(preview, paths.run_dir(run_id) / "video.mp4"))

    def state(s, progress=None):
        if progress:  # only open_montage passes progress: the slow reopen after a runtime recycle
            wait(progress, ("reopening your montage",))
        return SimpleNamespace(media=SimpleNamespace(candidates=cands), music=SimpleNamespace(tempo=120.0))

    for name, fn in (("generate", generate), ("recut", recut), ("export", export), ("state", state)):
        setattr(pipeline, name, fn)
    return pipeline
