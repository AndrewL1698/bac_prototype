"""Phase 24.1b: what the React app needs from the server (spec 24 section 6.2), with the pipeline stubbed. No GPU.

The demo-safety tests come first: with app.react_ui off the app is today's, and turning it on changes no endpoint.
"""

from __future__ import annotations

import secrets
from urllib.parse import quote

import httpx
import pytest

from test_gallery import _files, _wav

# what the React app and the 24.1a tests call: names and inputs must not change (they are append-only)
CONTRACT = {
    "/generate": ["files", "album", "song_file", "song_choice", "brief", "seed", "target_len", "excerpt_start",
                  "thumbs", "system"],
    "/recut": ["note"], "/export": [], "/open_montage": ["montage_id"],
    "/regenerate": ["montage_id", "song_file", "song_choice", "brief"], "/list_montages": [],
    "/rename_montage": ["montage_id", "title"], "/delete_montage": ["montage_id"],
    "/recut_with": ["note", "pins", "excluded"], "/app_info": [], "/cancel_run": [],
    # Pick a song for me: auto names, pinned here because the React create card calls them
    "/on_sp_connect": ["page_url"], "/on_sp_paste": ["text"],
    "/on_sp_suggest": ["files", "album", "hist_files", "mode", "yt_ok"], "/on_sp_use": ["choice", "yt_ok"],
    "/sp_suggest_montage": ["montage_id", "hist_files", "mode", "yt_ok"],
    "/lab_generate": ["files", "album", "song_file", "song_choice", "brief", "seed", "target_len", "excerpt_start",
                      "thumbs", "system"],
    "/open_run": ["run_id"],
}


@pytest.fixture
def dist(tmp_path):
    """A stand-in React build (web/dist)."""
    d = tmp_path / "dist"
    (d / "ui").mkdir(parents=True)
    (d / "index.html").write_text("<!doctype html><title>Montage</title><div id=root>REACT</div>")
    (d / "ui" / "app.js").write_text("console.log('montage')")
    return d


def _endpoints(url, auth=None):
    from gradio_client import Client
    api = Client(url, auth=auth, verbose=False).view_api(return_format="dict", print_info=False)
    return {k: [p["parameter_name"] for p in v["parameters"]] for k, v in api["named_endpoints"].items()}


def test_flag_off_is_todays_app(launch):
    from montage.config import get_config
    assert get_config().app.react_ui is False  # merged off: `/` stays the Gradio page until someone turns it on
    url = launch()
    page = httpx.get(url + "/").text
    assert "gradio_config" in page and "REACT" not in page
    ep = _endpoints(url)
    assert {k: ep.get(k) for k in CONTRACT} == CONTRACT


def test_react_owns_root_and_gradio_moves_to_simple(launch, dist):
    url = launch(react=dist)
    for path in ("/", "/new", "/m/f194beba"):
        r = httpx.get(url + path)
        assert r.status_code == 200 and "REACT" in r.text and r.headers["cache-control"] == "no-cache"
    assert httpx.get(url + "/ui/app.js").text == "console.log('montage')"
    for path in ("/simple", "/lab"):
        assert "gradio_config" in httpx.get(url + path).text
    assert "My montages" in httpx.get(url + "/simple").text
    assert _endpoints(url) == _endpoints(launch())  # same API either way


def test_sign_in_cookie_works_for_the_react_page(launch, dist):
    """The React page signs in through Gradio's own /login; the cookie then opens the API on the same origin."""
    pw = secrets.token_urlsafe(12)  # throwaway credential for this local test app
    url = launch(auth=("montage", pw), react=dist)
    with httpx.Client(base_url=url) as h:
        assert "REACT" in h.get("/").text  # the page itself is public; it shows its own sign-in form
        assert h.get("/gradio_api/login_check").status_code == 401
        assert h.post("/login", data={"username": "montage", "password": "nope"}).status_code == 400
        assert h.post("/login", data={"username": "montage", "password": pw}).status_code == 200
        assert h.get("/gradio_api/login_check").status_code == 200


def test_cut_json_and_recut_with(launch, tmp_path):
    from gradio_client import Client, handle_file

    from montage.app import gallery
    url = launch()
    client = Client(url, verbose=False)
    media = [handle_file(p) for p in _files(tmp_path / "up", ["a.jpg", "b.jpg", "c.jpg"])]
    out = client.predict(media, "", handle_file(_wav(tmp_path / "up" / "Road Trip.wav")), "", "warm", 0, 0, "",
                         False, "full", api_name="/generate")
    cut = out[-1]
    assert cut["montage_id"] == out[-2] and cut["song"] == "Road Trip" and cut["brief"] == "warm"
    assert cut["title"].startswith("Road Trip") and cut["tempo"] == 120 and cut["director"] == "Built-in"
    assert [s["candidate_id"] for s in cut["shots"]] == ["a000", "a001"] and cut["shots"][1]["label"] == "0:02 a001"
    assert cut["length_s"] == 4.0 and cut["pins"] == cut["excluded"] == [] and cut["editor_note"]
    for p in (cut["video"], cut["shots"][0]["thumb"]):  # the editor loads them by path
        assert httpx.get(f"{url}/gradio_api/file={quote(p)}").status_code == 200

    cut2 = client.predict("faster", ["a000"], ["a001"], api_name="/recut_with")[-1]
    assert [s["candidate_id"] for s in cut2["shots"]] == ["a000"] and cut2["shots"][0]["reason"] == "kept by you"
    assert cut2["pins"] == ["a000"] and cut2["excluded"] == ["a001"] and cut2["notes"] == ["faster"]
    assert cut2["labels"]["a001"] == "0:02 a001"  # a removed shot keeps its name for "Removed earlier"
    assert gallery.get(cut["montage_id"]).latest_run == cut2["run_id"] != cut["run_id"]
    cut3 = client.predict("", ["a000"], [], api_name="/recut_with")[-1]  # put it back
    assert len(cut3["shots"]) == 2


def test_app_info(launch, fresh_root, monkeypatch):
    from gradio_client import Client
    monkeypatch.delenv("SPOTIFY_CLIENT_ID", raising=False)
    _files(fresh_root / "demo" / "beach", ["IMG_1.jpg"])
    _wav(_files(fresh_root / "demo" / "songs", ["x.txt"])[0].replace("x.txt", "Sunny.wav"))
    info = Client(launch(locked=True), verbose=False).predict(api_name="/app_info")
    assert {k: info[k] for k in ("albums", "songs", "spotify", "locked")} == {
        "albums": ["beach"], "songs": ["Sunny.wav"], "spotify": False, "locked": True}
    assert ["Best vibe fit", "vibe"] in info["song_modes"] and info["youtube"] is False  # the Gradio page's options


def test_cancel_stops_the_run_and_saves_nothing(launch, monkeypatch, tmp_path):
    """Gradio can't stop a running handler; cancel_run makes the pipeline stop at its next step (React's Cancel)."""
    import time

    from gradio_client import Client, handle_file
    from stub_pipeline import install
    install(monkeypatch.setattr, tmp_path, delay=2.0)
    client = Client(launch(), verbose=False)
    media = [handle_file(p) for p in _files(tmp_path / "up", ["a.jpg", "b.jpg"])]
    job = client.submit(media, "", handle_file(_wav(tmp_path / "up" / "s.wav")), "", "", 0, 0, "", False, "full",
                        api_name="/generate")
    time.sleep(0.7)
    client.predict(api_name="/cancel_run")
    with pytest.raises(Exception, match="Cancelled"):
        job.result()
    time.sleep(2)  # the stub run is over by now: had it kept going, it would have saved a montage
    assert client.predict(api_name="/list_montages") == []
    client.predict(media, "", handle_file(_wav(tmp_path / "up" / "s.wav")), "", "", 0, 0, "", False, "full",
                   api_name="/generate")  # an old Cancel doesn't stop the next cut
    assert len(client.predict(api_name="/list_montages")) == 1


def test_web_tokens_match_the_gradio_theme():
    """web/src/tokens.css carries the Print Table colours from montage/app/theme.py (one look, two frontends)."""
    import re

    from montage.app import theme
    from montage.paths import REPO_ROOT
    css = (REPO_ROOT / "web" / "src" / "tokens.css").read_text()
    tokens = dict(re.findall(r"--([a-z-]+):\s*([^;]+);", css))
    for name in ("ground", "panel", "well", "input", "line", "line_strong", "text", "muted", "placeholder", "accent",
                 "accent_hover", "accent_soft", "ink", "print", "print_ink"):
        assert tokens[name.replace("_", "-")] == getattr(theme, name.upper()), name


def test_song_suggestions_for_a_saved_montage(launch, monkeypatch, tmp_path):
    """The React editor's Pick a song for me runs on the montage's own media, which never goes back to the browser."""
    from gradio_client import Client, handle_file

    from montage.app import gallery, songpick_ui
    seen = {}

    def suggest(media, hist, sp, mode, progress=None, youtube_ok=False):
        seen.update(media=media, mode=mode)
        return [("Song A - Artist", "a")], None, "picked for you"
    monkeypatch.setattr(songpick_ui, "suggest", suggest)
    client = Client(launch(), verbose=False)
    media = [handle_file(p) for p in _files(tmp_path / "up", ["a.jpg", "b.jpg"])]
    mid = client.predict(media, "", handle_file(_wav(tmp_path / "up" / "s.wav")), "", "", 0, 0, "", False, "full",
                         api_name="/generate")[-2]
    radio, note = client.predict(mid, None, "vibe", False, api_name="/sp_suggest_montage")
    assert seen == {"media": gallery.get(mid).media_paths, "mode": "vibe"} and note == "picked for you"
    with pytest.raises(Exception, match="no longer exists"):
        client.predict("nope", None, "vibe", False, api_name="/sp_suggest_montage")
