"""My montages (phase 24.1a, spec 24 section 6.1): every montage made on the everyday page, saved automatically.

One JSON list per person at DATA_ROOT/gallery/<user>.json, written only by the app process. A row follows its
montage's latest cut: Recut keeps the session, Regenerate (new song or brief) starts a new one. Uploads are copied
to DATA_ROOT/uploads/<user>/<sha256>/<original name> before Generate, so a saved montage reopens after the Colab
runtime is recycled. The original name is kept because ingest orders undated files by file time, then by name.
A song fetched from YouTube isn't copied: the montage points at its file in cache/youtube_audio/ (CLAUDE.md section
11). Neither folder is ever served by the app. The gallery belongs to the app's MONTAGE_USER: everyone who signs in
with the app password sees the same montages. Times are UTC; the dashboard shows them in the viewer's time zone.
"""

from __future__ import annotations

import hashlib
import shutil
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, field_validator

from montage import cache, paths
from montage.log import get_logger
from montage.types import UserError

log = get_logger("gallery")
_lock = threading.Lock()  # Gradio runs handlers in threads; each change is load -> edit -> save


class Montage(BaseModel):
    id: str
    title: str
    created: datetime
    updated: datetime
    brief: str
    song_path: str
    media_paths: list[str]
    session_ids: list[str]           # newest last; the last one is the live session
    latest_run: str
    exported_run: str | None = None
    length_s: float = 0.0

    @field_validator("created", "updated")
    @classmethod
    def _utc(cls, t: datetime) -> datetime:  # rows saved before times were UTC-aware: Colab's clock is UTC
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _store() -> Path:
    return paths.data_root() / "gallery" / f"{paths.user()}.json"


def uploads_dir() -> Path:
    return paths.data_root() / "uploads" / paths.user()


def _load() -> list[Montage]:
    return [Montage.model_validate(r) for r in cache.read_json(_store()) or []]


def _save(rows: list[Montage]) -> None:
    cache.write_json(_store(), [r.model_dump(mode="json") for r in rows])


def _find(rows: list[Montage], montage_id: str) -> Montage | None:
    return next((m for m in rows if m.id == montage_id), None)


def keep_upload(path: str) -> str:
    """Copy an uploaded file to the person's uploads folder (once per content) and return the copy's path.
    Demo media, earlier uploads and songs fetched from YouTube are already on Drive and stay where they are."""
    from montage.songpick.youtube import cached_original
    p = Path(path)
    if (song := cached_original(p)) is not None:
        return str(song)
    if any(p.resolve().is_relative_to(d.resolve()) for d in (paths.data_root() / "demo", uploads_dir())):
        return str(p)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(cache.CHUNK), b""):
            h.update(block)
    d = uploads_dir() / h.hexdigest()
    kept = next((f for f in d.iterdir() if not f.name.startswith(".")), None) if d.exists() else None
    if kept is None:
        # copy2 keeps the file time: ingest orders undated photos by it
        kept = paths.atomic_write(d / p.name, lambda tmp: shutil.copy2(p, tmp))
    return str(kept)


def _cut(run_id: str) -> tuple:
    """(session, length) of a cut, plus a cover that outlives the scratch thumbnails. Called outside the lock:
    after a runtime recycle, reading the thumbnails rebuilds the session."""
    from montage import pipeline
    edl = pipeline.load_edl(run_id)
    s = pipeline.session_for_run(run_id)
    try:
        cands = {c.id: c for c in pipeline.state(s).media.candidates}
        thumb = cands[edl.shots[0].candidate_id].thumb_path
        paths.atomic_write(paths.run_dir(run_id) / "cover.jpg", lambda tmp: shutil.copyfile(thumb, tmp))
    except Exception as e:  # noqa: BLE001  a tile without a picture is fine
        log.warning("no cover for run %s: %s", run_id, e)
    return s, edl.shots[-1].end if edl.shots else 0.0


def save_new(run_id: str, brief: str) -> Montage:
    """Save the montage a Generate just made (its first cut)."""
    s, length = _cut(run_id)
    now = _now()
    m = Montage(id=secrets.token_hex(4), title=f"{Path(s.song_path).stem} · {now:%b} {now.day}", created=now,
                updated=now, brief=brief, song_path=s.song_path, media_paths=s.media_paths,
                session_ids=[s.session_id], latest_run=run_id, length_s=length)
    with _lock:
        _save([*_load(), m])
    return m


def follow(montage_id: str, run_id: str, brief: str | None = None) -> Montage | None:
    """Point a montage at a newer cut (Recut, or Regenerate with `brief`). A deleted montage stays deleted."""
    s, length = _cut(run_id)
    with _lock:
        rows = _load()
        m = _find(rows, montage_id)
        if m is None:
            return None
        if s.session_id not in m.session_ids:  # Regenerate: a new session, maybe a new song
            m.session_ids.append(s.session_id)
            m.song_path = s.song_path
        if brief is not None:
            m.brief = brief
        m.latest_run, m.updated, m.length_s = run_id, _now(), length
        _save(rows)
    return m


def mark_exported(montage_id: str, run_id: str) -> None:
    with _lock:
        rows = _load()
        m = _find(rows, montage_id)
        if m is not None:
            m.exported_run = run_id
            _save(rows)


def get(montage_id: str) -> Montage:
    m = _find(_load(), montage_id)
    if m is None:
        raise UserError("That montage no longer exists.")
    return m


def tile(m: Montage) -> dict:
    """What the dashboard shows for one montage. Paths are under runs/, which the app serves."""
    run = paths.data_root() / "runs"
    exported = m.exported_run is not None and m.exported_run == m.latest_run
    cover = run / m.latest_run / "cover.jpg"
    return {"id": m.id, "title": m.title, "song": Path(m.song_path).stem, "length_s": round(m.length_s, 1),
            "date": m.updated.isoformat(timespec="minutes"), "exported": exported,
            "cover": str(cover) if cover.exists() else None,
            "video": str(run / m.latest_run / "video.mp4") if exported else None}


def listing() -> list[dict]:
    """Tiles, most recently changed first."""
    return [tile(m) for m in sorted(_load(), key=lambda m: m.updated, reverse=True)]


def rename(montage_id: str, title: str) -> Montage:
    title = " ".join((title or "").split())[:80]
    if not title:
        raise UserError("A title can't be empty.")
    with _lock:
        rows = _load()
        m = _find(rows, montage_id)
        if m is None:
            raise UserError("That montage no longer exists.")
        m.title = title
        _save(rows)
    return m


def _sessions(m: Montage) -> list:
    from montage import pipeline
    out = []
    for sid in m.session_ids:
        try:
            out.append(pipeline.load_session(sid))
        except UserError:  # already gone
            pass
    return out


def _files(m: Montage) -> set[str]:
    """Every file a montage has used: Regenerate may have switched its song more than once."""
    return {*m.media_paths, m.song_path, *(s.song_path for s in _sessions(m))}


def delete(montage_id: str) -> None:
    """Remove the montage, every run and session it made, and its uploads no other montage uses.
    Demo media and the shared content-addressed caches stay."""
    with _lock:
        rows = _load()
        m = _find(rows, montage_id)
        if m is None:
            raise UserError("That montage no longer exists.")
        rows.remove(m)
        unused = _files(m) - set().union(*map(_files, rows))  # read from the sessions, so before deleting them
        for s in _sessions(m):
            for run_id in s.runs:
                shutil.rmtree(paths.data_root() / "runs" / run_id, ignore_errors=True)
            (paths.sessions_dir() / f"{s.session_id}.json").unlink(missing_ok=True)
        for p in unused:
            if Path(p).parent.parent == uploads_dir():
                shutil.rmtree(Path(p).parent, ignore_errors=True)
        _save(rows)
