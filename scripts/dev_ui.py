"""Run the app on a laptop with no GPU, for working on the React app (web/) and the Gradio pages.

The pipeline is stubbed (tests/stub_pipeline.py): Generate takes a few seconds, with progress, and returns a test
pattern video with flat-colour shots. Montages, uploads and runs persist under ./data/dev (gitignored). Needs the
pinned gradio and FFmpeg; no PyTorch.

    python scripts/dev_ui.py               # API, /simple and /lab at http://localhost:7860
    cd web && npm run dev                  # the React app at http://localhost:5173 (talks to :7860)
    python scripts/dev_ui.py --built       # serve the React build (cd web && npm run build) at http://localhost:7860/
    python scripts/dev_ui.py --password    # sign-in on, as on a share link with the APP_PASSWORD Secret
"""

from __future__ import annotations

import argparse
import os
import secrets
import shutil
import sys
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def sample_media(data: Path) -> None:
    """A demo album and a demo song, so the sample links show (silent song, flat-colour photos)."""
    from PIL import Image

    from stub_pipeline import COLOURS
    album = data / "demo" / "sample_album"
    if not album.exists():
        album.mkdir(parents=True)
        for i, c in enumerate(COLOURS):
            Image.new("RGB", (640, 360), c).save(album / f"IMG_{i:04d}.jpg")
    song = data / "demo" / "songs" / "Sample song.wav"
    if not song.exists():
        song.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(song), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(b"\0\0" * 8000 * 30)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--built", action="store_true", help="serve web/dist at / (Gradio's page moves to /simple)")
    ap.add_argument("--password", action="store_true", help="turn sign-in on with a fresh random password")
    ap.add_argument("--delay", type=float, default=4.0, help="seconds each stubbed Generate/Recut takes")
    ap.add_argument("--shots", type=int, default=12)
    args = ap.parse_args()
    if not shutil.which("ffmpeg"):
        sys.exit("FFmpeg is needed for the stub preview video (brew install ffmpeg).")

    data = Path(os.environ.setdefault("MONTAGE_DATA_ROOT", str(REPO / "data" / "dev")))
    os.environ.setdefault("MONTAGE_SCRATCH", str(data / "scratch"))
    os.environ.setdefault("MONTAGE_USER", "dev")
    os.environ.pop("MONTAGE_APP_PASSWORD", None)
    if args.password:
        pw = secrets.token_urlsafe(9)
        os.environ["MONTAGE_APP_PASSWORD"] = pw
        print(f"Sign in with: montage / {pw}", flush=True)
    sys.path.insert(0, str(REPO / "tests"))
    from stub_pipeline import install

    from montage.app import gradio_app
    sample_media(data)
    (data / "dev").mkdir(parents=True, exist_ok=True)
    install(setattr, data / "dev", n_shots=args.shots, delay=args.delay, big=True)
    gradio_app.get_clip = lambda: None  # no CLIP to preload
    return gradio_app.main(["--host", "127.0.0.1", "--port", str(args.port), "--react" if args.built else "--no-react"])


if __name__ == "__main__":
    raise SystemExit(main())
