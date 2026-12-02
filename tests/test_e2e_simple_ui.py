"""Phase 24.0 acceptance: the everyday page `/` and the team lab `/lab` (spec 24 section 9).

The browser tests drive the real app on synthetic fixtures (Colab; chromium via `playwright install --with-deps
chromium`). Only the full flow needs a GPU and FFmpeg; the lab and phone-width checks run on CPU. They select by role, label or elem_id, never by Gradio's class names.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time

import pytest

from conftest import gpu_available

PORT = 7875
CUT_TIMEOUT = 600_000  # ms: a first generate on fixtures includes model loads


def _button(demo, label):
    return next(b for b in demo.blocks.values() if type(b).__name__ == "Button" and b.value == label)


def test_pages_and_endpoints(fresh_root):
    """Contract names stay on `/`; the lab's copies are prefixed; sample links hide without demo media."""
    pytest.importorskip("gradio")
    from montage.app.gradio_app import build_app
    demo = build_app()
    names = {d.get("api_name") for d in demo.get_config_file()["dependencies"]}
    assert {"generate", "recut", "export", "lab_generate", "lab_recut", "lab_export", "open_run", "naive",
            "load_pair", "vote_left"} <= names
    assert [p[0] for p in demo.get_config_file()["pages"]] == ["", "lab"]
    assert not _button(demo, "Try with sample photos").parent.visible
    assert not _button(demo, "Use a sample song").parent.visible


def test_sample_links_with_demo_media(fresh_root):
    pytest.importorskip("gradio")
    (fresh_root / "demo" / "album_a").mkdir(parents=True)
    (fresh_root / "demo" / "album_a" / "a.jpg").write_bytes(b"")
    (fresh_root / "demo" / "songs").mkdir(parents=True)
    (fresh_root / "demo" / "songs" / "s.wav").write_bytes(b"")
    from montage.app.gradio_app import build_app
    demo = build_app()
    assert _button(demo, "Try with sample photos").parent.visible
    assert _button(demo, "Use a sample song").parent.visible


@pytest.fixture(scope="module")
def app_url(fixtures, tmp_path_factory):
    pytest.importorskip("pytest_playwright")
    root = tmp_path_factory.mktemp("e2e")
    data = root / "data"
    album = data / "demo" / "fixtures_album"
    album.mkdir(parents=True)
    (data / "demo" / "songs").mkdir(parents=True)
    for f in fixtures.iterdir():
        if f.suffix in (".mp4", ".mov", ".jpg"):
            shutil.copy(f, album / f.name)
    shutil.copy(fixtures / "song_sections.wav", data / "demo" / "songs" / "song_sections.wav")
    env = {**os.environ, "MONTAGE_DATA_ROOT": str(data), "MONTAGE_SCRATCH": str(root / "scratch"),
           "MONTAGE_USER": "e2e", "MONTAGE_CONFIG": str(root / "cfg.yaml"), "MONTAGE_APP_PASSWORD": ""}
    (root / "cfg.yaml").write_text("director:\n  use_llm: false\n")
    log = open(root / "app.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "montage.app.gradio_app", "--port", str(PORT)], env=env,
                            stdout=log, stderr=subprocess.STDOUT)
    url_file = data / "jobs" / "e2e" / "app.url"
    t0 = time.time()
    while not url_file.exists() and time.time() - t0 < 120 and proc.poll() is None:
        time.sleep(1)
    try:
        if not url_file.exists():
            pytest.fail("app did not start: " + (root / "app.log").read_text()[-2000:])
        yield f"http://127.0.0.1:{PORT}"
    finally:
        proc.terminate()
        proc.wait(timeout=20)


def _video_src(page) -> str:
    return page.locator("#monitor video").get_attribute("src") or ""


@pytest.mark.e2e
@pytest.mark.gpu
@pytest.mark.media
def test_everyday_flow(app_url, fixtures, page):
    if not gpu_available():
        pytest.skip("no GPU: the flow runs the real pipeline")
    from playwright.sync_api import expect
    page.goto(app_url + "/")
    generate = page.get_by_role("button", name="Generate")
    expect(generate).to_be_disabled()
    media = sorted(str(f) for f in fixtures.iterdir() if f.suffix in (".mp4", ".mov", ".jpg"))
    page.locator("#media input[type=file]").set_input_files(media)
    expect(generate).to_be_disabled()  # still no song
    page.locator("#song input[type=file]").set_input_files(str(fixtures / "song_sections.wav"))
    expect(generate).to_be_enabled(timeout=60_000)

    generate.click()
    page.wait_for_function("() => document.querySelector('#monitor video')?.src", timeout=CUT_TIMEOUT)
    expect(page.locator("#summary")).to_contain_text("photos and videos", timeout=30_000)
    expect(page.locator("#editor-note")).not_to_contain_text("shows up here")
    expect(page.get_by_role("button", name="Generate")).to_be_hidden()  # the steps folded into the summary
    first = _video_src(page)

    page.locator("#strip button").first.click()
    page.get_by_role("button", name="Keep").click()
    recut = page.get_by_role("button", name="Recut · 1 change")
    recut.click()
    expect(page.locator("#monitor video")).not_to_have_attribute("src", first, timeout=CUT_TIMEOUT)

    with page.expect_download(timeout=CUT_TIMEOUT) as dl:
        page.get_by_role("button", name="Export 1080p").click()
    assert dl.value.suggested_filename.endswith(".mp4")

    # Gradio puts elem_classes on the Markdown wrapper and on its inner .prose div: pick the inner one
    run_id = page.locator(".prose.runid").inner_text().removeprefix("run ").strip()
    page.goto(app_url + "/lab")
    page.get_by_placeholder("Run id").fill(run_id)
    page.get_by_role("button", name="Open").click()
    page.wait_for_function("() => document.querySelector('#monitor video')?.src", timeout=CUT_TIMEOUT)
    expect(page.locator("#strip button").first).to_be_visible()


@pytest.mark.e2e
def test_lab_page(app_url, page):
    from playwright.sync_api import expect
    page.goto(app_url + "/lab")
    expect(page.get_by_role("button", name=re.compile("^Advanced"))).to_be_visible()
    page.get_by_role("button", name=re.compile("^Lab")).click()  # a closed accordion renders its tabs on open
    for tab in ("Under the hood", "Compare", "Rate"):
        expect(page.get_by_role("tab", name=tab)).to_be_visible()


@pytest.mark.e2e
def test_phone_width(app_url, page):
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(app_url + "/")
    page.get_by_role("button", name="Generate").wait_for()
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
