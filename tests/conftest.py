from __future__ import annotations

import json
import os
import shutil
import socket
from pathlib import Path

import pytest

# Local Windows/conda: numpy (MKL) and torch ship different OpenMP runtimes; once a test imports
# torch, the next BLAS call aborts the interpreter. Colab is unaffected.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures"


@pytest.fixture(autouse=True, scope="session")
def _isolated_data_root(tmp_path_factory):
    """Tests never touch the real DATA_ROOT (the shared Drive on Colab)."""
    root = tmp_path_factory.mktemp("data_root")
    old = {k: os.environ.get(k) for k in ("MONTAGE_DATA_ROOT", "MONTAGE_SCRATCH", "MONTAGE_USER", "MONTAGE_JOB_NAME")}
    os.environ["MONTAGE_DATA_ROOT"] = str(root)
    os.environ["MONTAGE_SCRATCH"] = str(root / "scratch")
    os.environ["MONTAGE_USER"] = "test"
    os.environ.pop("MONTAGE_JOB_NAME", None)
    from montage import config
    config.reset()
    yield root
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture
def fresh_root(tmp_path, monkeypatch):
    """A per-test empty DATA_ROOT."""
    monkeypatch.setenv("MONTAGE_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("MONTAGE_SCRATCH", str(tmp_path / "scratch"))
    return tmp_path / "data"


def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@pytest.fixture
def stub_pipeline(fresh_root, tmp_path, monkeypatch):
    """generate/recut/export write a real session, EDL and run folder without touching models (stub_pipeline.py)."""
    from stub_pipeline import install
    return install(monkeypatch.setattr, tmp_path)


@pytest.fixture
def launch(stub_pipeline):
    """launch(locked=False, auth=None, react=None) -> url of an in-process app on a free port, pipeline stubbed.
    react: a React build folder (web/dist) to serve at / (the everyday page then moves to /simple)."""
    pytest.importorskip("gradio")
    if not have_ffmpeg():
        pytest.skip("needs FFmpeg for the stub preview video")
    from montage.app.gradio_app import build_app, react_app, served_paths
    demos = []

    def start(locked=False, auth=None, react=None):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        demo = build_app(locked=locked, react=react is not None)
        demo.queue(default_concurrency_limit=1)
        allowed, blocked = served_paths()
        demo.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True,
                    allowed_paths=allowed, blocked_paths=blocked, auth=auth,
                    _app=react_app(react) if react is not None else None)
        demos.append(demo)
        return f"http://127.0.0.1:{port}"

    yield start
    for d in demos:
        d.close()


@pytest.fixture(scope="session")
def fixtures() -> Path:
    if not (FIXTURES / "truth.json").exists():
        pytest.skip("fixtures not generated (python scripts/make_fixtures.py)")
    return FIXTURES


@pytest.fixture(scope="session")
def truth(fixtures) -> dict:
    return json.loads((fixtures / "truth.json").read_text())


def beat_this_available() -> bool:
    """False when the Beat This! checkpoint cannot be loaded (e.g. its host is down and none is cached)."""
    try:
        from montage.music.beats import _get_beat_this
        _get_beat_this()
        return True
    except Exception:
        return False


def gpu_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False
