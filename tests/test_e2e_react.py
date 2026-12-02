"""Phase 24.1b acceptance (spec 24 section 9): the React app in a real browser, with the pipeline stubbed. No GPU.

Builds web/dist once (scripts/build_web.py, needs Node), launches the app in-process (conftest.launch) and drives it
with Playwright (pytest-playwright's `page`). Selectors are roles, labels and visible copy, as a user finds things.
State a test doesn't look at (a saved montage) is set up through gradio_client, which is faster than the card.
"""

from __future__ import annotations

import re
import secrets
import shutil
import subprocess
import sys
import time

import pytest

from conftest import REPO
from test_gallery import _files, _wav

pytest.importorskip("pytest_playwright")
from playwright.sync_api import Page, expect  # noqa: E402

pytestmark = pytest.mark.e2e


@pytest.fixture(scope="module")
def dist():
    """web/dist, built once (build_web.py skips the build when the sources haven't changed)."""
    if not (shutil.which("node") and shutil.which("npm")):
        pytest.skip("needs Node and npm to build the React app")
    subprocess.run([sys.executable, str(REPO / "scripts" / "build_web.py")], check=True)
    return REPO / "web" / "dist"


@pytest.fixture
def app(launch, dist, fresh_root) -> str:
    """The React app with one demo album and one demo song (they must exist before launch)."""
    _files(fresh_root / "demo" / "beach", ["IMG_1.jpg"])
    (fresh_root / "demo" / "songs").mkdir(parents=True)
    _wav(fresh_root / "demo" / "songs" / "Sunny.wav")
    return launch(react=dist)


def _montage(url: str, folder) -> str:
    """Save a montage (song "Road Trip") the quick way, without the browser; returns its id."""
    from gradio_client import Client, handle_file
    media = [handle_file(p) for p in _files(folder / "up", ["a.jpg", "b.jpg"])]
    out = Client(url, verbose=False).predict(media, "", handle_file(_wav(folder / "up" / "Road Trip.wav")), "", "warm",
                                             0, 0, "", False, "full", api_name="/generate")
    return out[-2]


def _list(url: str) -> list[dict]:
    from gradio_client import Client
    return Client(url, verbose=False).predict(api_name="/list_montages")


def _card(page: Page, url: str):
    """Open the create card once app_info has arrived (the demo song makes "Song source" show up then). The card
    remounts its song picker at that moment, and a file set on the old picker's input in that instant is lost."""
    page.goto(f"{url}/new")
    card = page.get_by_role("dialog", name="New montage")
    expect(card.get_by_role("radiogroup", name="Song source")).to_be_visible()
    return card


def _tiles(page: Page):
    return page.get_by_role("main").get_by_role("listitem")


def _shots(page: Page):
    return page.get_by_role("group", name="Shots").get_by_role("button")


def _video(page: Page):
    return page.locator("video")  # the monitor's <video> has no ARIA role; the tag is its only handle


def test_password_is_required(launch, dist, page: Page):
    from gradio_client import Client
    pw = secrets.token_urlsafe(12)  # throwaway credential for this local test app
    url = launch(auth=("montage", pw), react=dist)
    with pytest.raises(Exception):
        Client(url, verbose=False).predict(api_name="/list_montages")
    page.goto(url)
    page.get_by_label("Password").fill("not it")
    page.get_by_role("button", name="Sign in").click()
    expect(page.get_by_role("alert")).to_have_text("That username and password don't match.")
    page.get_by_label("Password").fill(pw)
    page.get_by_role("button", name="Sign in").click()
    expect(page.get_by_role("heading", name="My montages")).to_be_visible()


def test_new_opens_the_card_and_back_closes_it(app, page: Page):
    page.goto(app)
    expect(page.get_by_text("Your montages appear here as prints after you Generate.")).to_be_visible()
    page.get_by_role("main").get_by_role("link", name="+ New montage").click()
    expect(page).to_have_url(f"{app}/new")
    expect(page.get_by_role("dialog", name="New montage")).to_be_visible()
    page.go_back()
    expect(page).to_have_url(f"{app}/")
    expect(page.get_by_role("dialog")).to_have_count(0)


def test_generate_opens_the_editor_and_saves_a_tile(app, page: Page, monkeypatch, tmp_path):
    from stub_pipeline import install
    install(monkeypatch.setattr, tmp_path, delay=1.0)  # long enough to see the progress
    card = _card(page, app)
    generate = card.get_by_role("button", name="Generate")
    expect(generate).to_be_disabled()
    card.get_by_label("Photos and videos").set_input_files(_files(tmp_path / "up", ["a.jpg", "b.jpg"]))
    expect(generate).to_be_disabled()
    card.get_by_label("Drop a song here").set_input_files(_wav(tmp_path / "up" / "Road Trip.wav"))
    generate.click()
    expect(card.get_by_role("progressbar")).to_be_visible()
    expect(page).to_have_url(re.compile(r"/m/\w+$"))
    expect(_video(page)).to_have_count(1)
    expect(_shots(page)).to_have_count(2)
    page.get_by_role("link", name="My montages").click()
    expect(_tiles(page)).to_have_count(1)
    expect(_tiles(page)).to_contain_text("Road Trip")


def test_rename_and_delete_a_tile(app, page: Page, tmp_path):
    _montage(app, tmp_path)
    page.goto(app)
    tile = _tiles(page)
    tile.get_by_role("button", name="Rename").click()
    tile.get_by_label("Title").fill("Beach day")
    tile.get_by_label("Title").press("Enter")
    expect(tile.get_by_role("link")).to_contain_text("Beach day")
    tile.get_by_role("button", name="Delete").click()
    expect(tile).to_contain_text('Delete "Beach day"? Its cuts and uploads go too.')
    tile.get_by_role("button", name="Keep").click()  # changed my mind
    expect(tile.get_by_role("link")).to_contain_text("Beach day")
    tile.get_by_role("button", name="Delete").click()
    tile.get_by_role("button", name="Delete").click()  # the confirm's own Delete
    expect(page.get_by_text("Your montages appear here as prints after you Generate.")).to_be_visible()
    assert _list(app) == []


def test_keep_remove_and_recut(app, page: Page, tmp_path):
    page.goto(f"{app}/m/{_montage(app, tmp_path)}")
    expect(_shots(page)).to_have_count(2)
    before = _video(page).get_attribute("src")
    _shots(page).nth(0).click()
    page.get_by_role("button", name="Keep", exact=True).click()
    _shots(page).nth(1).click()
    page.get_by_role("button", name="Remove", exact=True).click()
    changes = page.get_by_role("status").filter(has_text="Keep")
    expect(changes.get_by_role("listitem")).to_have_text(["Keep 0:00 a000", "Remove 0:02 a001"])
    page.get_by_role("button", name="Recut · 2 changes").click()
    expect(_video(page)).not_to_have_attribute("src", before)
    expect(_shots(page)).to_have_count(1)
    expect(_shots(page)).to_contain_text("a000")
    expect(page.get_by_text("Removed earlier: 0:02 a001")).to_be_visible()


def test_new_song_and_brief_regenerate(app, page: Page, tmp_path):
    page.goto(f"{app}/m/{_montage(app, tmp_path)}")
    expect(page.get_by_text("Now: Road Trip")).to_be_visible()
    before = _video(page).get_attribute("src")
    page.get_by_role("radiogroup", name="Song source").get_by_text("Demo song").click()  # the pill covers its radio
    expect(page.get_by_role("combobox", name="Demo song")).to_have_value("Sunny.wav")
    page.get_by_label("Director's brief").fill("faster, more of the beach")
    page.get_by_role("button", name="Regenerate").click()
    expect(_video(page)).not_to_have_attribute("src", before)
    expect(page.get_by_text("Now: Sunny")).to_be_visible()
    expect(page.get_by_label("Director's brief")).to_have_value("faster, more of the beach")
    page.get_by_role("link", name="My montages").click()
    expect(_tiles(page)).to_have_count(1)
    expect(_tiles(page)).to_contain_text("Sunny")


def test_export_downloads_an_mp4(app, page: Page, tmp_path):
    page.goto(f"{app}/m/{_montage(app, tmp_path)}")
    export = page.get_by_role("button", name="Export 1080p")
    expect(export).to_be_enabled()
    with page.expect_download() as download:
        export.click()
    assert download.value.suggested_filename.endswith(".mp4")
    assert download.value.path().stat().st_size > 0
    page.get_by_role("link", name="My montages").click()
    expect(_tiles(page)).to_contain_text("Exported")
    expect(_tiles(page).get_by_role("link", name="Download")).to_be_visible()


def test_cancel_saves_nothing(app, page: Page, monkeypatch, tmp_path):
    from stub_pipeline import install
    install(monkeypatch.setattr, tmp_path, delay=4.0)
    card = _card(page, app)
    card.get_by_label("Photos and videos").set_input_files(_files(tmp_path / "up", ["a.jpg", "b.jpg"]))
    card.get_by_label("Drop a song here").set_input_files(_wav(tmp_path / "up" / "Road Trip.wav"))
    card.get_by_role("button", name="Generate").click()
    expect(card.get_by_role("progressbar", name="reading your photos")).to_be_visible()  # the cut itself is running
    card.get_by_role("button", name="Cancel").click()
    expect(card.get_by_role("button", name="Generate")).to_be_enabled()
    expect(card.get_by_label("Photos and videos")).to_be_enabled()
    expect(card.get_by_role("alert")).to_have_count(0)  # a Cancel is not an error
    expect(page).to_have_url(f"{app}/new")
    time.sleep(4)  # the stub run is over by now: had it kept going, it would have saved a montage
    assert _list(app) == []
    page.goto(app)
    expect(page.get_by_text("Your montages appear here as prints after you Generate.")).to_be_visible()


def test_no_horizontal_scroll_on_a_phone(app, page: Page, tmp_path):
    mid = _montage(app, tmp_path)
    page.set_viewport_size({"width": 390, "height": 844})
    for path, ready in (("/", lambda: _tiles(page)), ("/new", lambda: page.get_by_role("radiogroup", name="Song source")),
                        (f"/m/{mid}", lambda: _shots(page).first)):
        page.goto(app + path)
        expect(ready()).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth") <= 390, path


def test_unknown_montage_goes_back_to_the_dashboard(app, page: Page):
    page.goto(f"{app}/m/nope")
    expect(page).to_have_url(f"{app}/")
    expect(page.get_by_role("alert")).to_have_text("That montage no longer exists.")
