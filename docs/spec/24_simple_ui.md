# Phase 24: Simple everyday UI

ROADMAP F5 and F6. Owner Andrew; Track 4 (Keshav) reviews. Phase 23 ("My montages" gallery, F5) is folded in as 24.1a.

Goal: someone with a folder of trip photos and no editing background opens the app, does three obvious things, and gets a montage. Today's page shows every control at once (Spotify connect and code paste, upload/demo radios, the song-pick accordion, Advanced, a three-column workspace, the Revise panel and the Lab). Phase 24 keeps everything the pipeline does and changes only what the user sees.

The work comes in stages, and each one ships on its own PR:
- **24.0** simplifies the page inside Gradio (layout, `theme.py`, CSS). No new stack.
- **24.1a** adds the "My montages" gallery backend: saved montages, uploads kept on Drive, gallery endpoints, basic auth. No new UI.
- **24.1b** adds a React (TypeScript) frontend with two pages, a dashboard of past montages and the editor, that calls the running Gradio backend through `@gradio/client`.
- **24.2** is a full FastAPI + React switch, done only if a trigger in section 7 is hit.

## 1. Goals and non-goals

Goals:
- A guided 3-step flow on the main page: add photos/videos, pick a song, generate.
- A calmer look in the existing Print Table style.
- Team tools (plots, ablations, votes) moved off the main page but still one click away.
- Past montages saved automatically and reopenable after the Colab runtime is recycled (24.1a), browsed on a dashboard (24.1b).

Non-goals (unchanged from CLAUDE.md and ROADMAP):
- No timeline editor. This is a montage maker, not a video editor. Revising stays notes + keep/remove + recut.
- No transitions, filters or text overlays (v1 is cuts only).
- No relabelling: buttons and fields keep their current names (Generate, Recut, Director's brief, Export 1080p, ...).
- No pipeline, model or EDL changes. The UI only calls `pipeline.generate()` / `pipeline.recut()` through the existing handlers.

## 2. Everyday flow in Gradio (`/`, then `/simple` once 24.1b lands)

Before the first cut:

```
+--------------------------------------------------------------+
| Montage                                                      |
| Have Spotify? Connect first for song picks.   [Connect]      |
|                                                              |
| 1  Add photos and videos                                     |
|    [ drop files here ]          Try with sample photos       |
|                                                              |
| 2  Pick a song                                               |
|    [ upload a song ]            Use a sample song            |
|    > Pick a song for me (Spotify)                            |
|                                                              |
| 3  Director's brief (optional)                               |
|    [ ............................................. ]         |
|                                   [ Generate ]               |
+--------------------------------------------------------------+
```

After the first cut, the steps collapse into a one-line summary (photos, song, brief; click to edit) and the result fills the page:

```
+--------------------------------------------------------------+
| 42 photos . "Song name" . brief          [edit]              |
|                                                              |
| +--------------------------------+  Director                 |
| |                                |  editor's note            |
| |           video                |  notes history            |
| |                                |  > The plan               |
| +--------------------------------+                           |
|          [ Export 1080p ]                                    |
|                                                              |
| Revise   pick a shot, keep or remove it, add a note, recut   |
| [storyboard strip ..........................................]|
| selected shot [Keep][Remove] | note box | Changes [Recut]    |
|                              |          | Put back removed   |
+--------------------------------------------------------------+
```

Rules:
- **Steps.** Generate stays disabled until step 1 has media and step 2 has a song. The brief is optional, as it already is in the pipeline.
- **Spotify.** Connecting reloads the page (Spotify sends the browser back), so in 24.0 the Connect line sits above step 1, where today's button already is. 24.1 removes the reload (section 6).
- **Sample media.** "Try with sample photos" and "Use a sample song" appear only when `DATA_ROOT/demo` has albums or songs (`demo_albums()`, `demo_songs()`). They replace today's Upload/Demo radios, and upload stays the default. Live demos run from `/`.
- **Export.** One Export 1080p button under the video renders the 1080p file through the existing `export` endpoint, shows progress on the video, then downloads the MP4. It replaces the top-bar button and the separate file box.
- **Revise and Director.** Both stay complete: the Revise panel as today (storyboard, selected shot with Keep/Remove, note box, Changes, Recut, Put back removed shots) and the Director column (editor's note, notes history, "The plan" accordion). Only their styling changes.
- **Hidden on `/`:** the Lab (curves, per-shot costs, stage timings, plan JSON, Compare, Rate) and Advanced (seed, target length, excerpt start, thumbnails, system). Generate uses the config defaults for those.

## 3. Team lab (`/lab`)

Today's full app moves unchanged to a second page at `/lab` (Gradio multipage: `Blocks.route`; check the exact API in the pinned `gradio==6.30.0` at the start of 24.0). Everything the team uses for demos and evaluation stays there: Advanced, Under the hood, Compare, Rate.

Each page has its own `gr.State`, so the lab doesn't see the session from `/`. The lab gets a "Run id" box that reopens a run with `pipeline.session_for_run(run_id)`. The everyday page shows the run id in small muted text under the video for the team.

Both pages share one server, so there's one share link and one `served_paths()` allow/block list.

## 4. Look

Keep **Print Table** (`montage/app/theme.py`): neutral black table, white instant-print frames, one signal red, Archivo, contrast already checked. Make it calmer:
- more whitespace between steps, fewer panel borders (steps are separated by space and the step number, not boxes);
- one primary (red) button visible at a time: Generate before the first cut, Recut after it;
- larger step titles and primary buttons; secondary actions as text links;
- keep the existing contrast pairs; any new color gets its ratio in the `theme.py` comment.

24.1 reuses the same tokens as CSS variables (`--ground`, `--panel`, `--accent`, ...), generated from or copied next to `theme.py`, so both UIs match.

## 5. Stage 24.0: Gradio cleanup

What changes, by today's component in `montage/app/gradio_app.py`:

| Today | 24.0 on `/` |
|---|---|
| Top bar: wordmark + Export 1080p | Wordmark only; Export moves under the video |
| Media panel: Connect Spotify, source radios, uploads, song-pick accordion, Advanced | Steps 1 and 2; Connect line above step 1; sample links replace the radios; Advanced moves to `/lab` |
| Director panel: brief, Generate, editor's note, notes, The plan | Step 3 holds the brief and Generate; after the first cut, the Director column (note, notes, The plan) sits beside the video |
| Monitor column: video, readout, export file box | Video and readout; the file box goes away (Export downloads directly) |
| Revise panel | Unchanged, restyled; shown only after the first cut |
| Lab accordion | Moves to `/lab` |

Contract: the `generate`, `recut`, `export`, `naive`, `load_pair` and `vote_*` endpoints keep their names, inputs and outputs. In particular, the first 11 outputs of generate/recut (`tests/test_app.py`) stay as they are. 24.1 depends on them. Hidden components that are still endpoint inputs (seed, system, ...) stay in the Blocks with `visible=False` and default values.

## 6. Stage 24.1: dashboard of past montages and a React editor

Two PRs: 24.1a (backend) first, then 24.1b (React).

### 6.1 Stage 24.1a: "My montages" gallery backend

This is phase 23 / ROADMAP F5, folded into phase 24 (PLAN Decisions, 2026-12-01). It ships before any React code and is tested with plain pytest.

- **Saved automatically.** A montage is saved after its first successful Generate (the preview), by the shared backend handler. Generate on the Gradio everyday page (`/`, later `/simple`) and in React saves; nothing on `/lab` (Generate there, Compare, Rate) saves.
- **Store.** One JSON list per person, `DATA_ROOT/gallery/<user>.json`, rewritten atomically on each change and written only by the app process (one writer at a time), never committed. (Not SQLite: its locking and journal files are unreliable on Colab's Drive mount; PLAN Decisions, 2026-12-02.) One row per montage: id, title, created, updated, brief, song path, media paths, session ids (newest last: Regenerate starts a new session), latest run id, exported run id, length. The gallery belongs to the app's `MONTAGE_USER`, not to whoever signs in: everyone with the app password sees (and can delete) the same montages. Times are stored in UTC; the dashboard shows them in the viewer's time zone. The row is a pydantic model local to `montage/app/gallery.py`; it is not a pipeline contract, so `Session`, `types.py` and `schemas.md` don't change. Paths come from `montage.paths`.
- **Uploads kept on Drive.** Before Generate runs, the handler copies uploaded photos, videos and the song to `DATA_ROOT/uploads/<user>/<sha256>/<original name>` (atomic write, file time kept, skipped if the hash exists; the name and file time are kept because ingest orders undated files by file time, then by name) and passes those paths to the pipeline, so the saved `Session` points at files that survive a runtime recycle. Demo media is already on Drive and isn't copied, and neither is a song fetched from YouTube: the montage points at its file in `cache/youtube_audio/` (CLAUDE.md section 11), which delete never touches. `uploads/` and `gallery/` are never served paths.
- **One entry per montage, always the latest cut.** Recut and Regenerate update the same row to the newest run and session. Older runs stay on Drive; there is no version browser.
- **Title.** Defaults to `<song name> · <date>`; renamable.
- **Exported.** Export sets the row's exported run. A tile shows "Exported" (and offers Download) only while that equals the latest run, so the badge clears after a new cut.
- **Delete.** Removes the row, the runs and sessions of all its sessions, and its uploads (including songs it used before a Regenerate) that no other montage of this user uses. Demo media and the shared content-addressed caches stay.
- **Endpoints** (Gradio named endpoints, so `@gradio/client` can call them):
  - `list_montages()`: rows most recently changed first, each with id, title, song name, length, date, exported flag, the first shot's thumbnail (`runs/<run>/cover.jpg`, copied when the cut is saved because storyboard thumbnails live on scratch) and the exported video while the badge shows. Paths are under `runs/`, which the app serves.
  - `open_montage(id)`: loads the session and returns what generate returns (the first 11 outputs unchanged) plus the row's song, brief and title, so the editor opens as after a Generate.
  - `rename_montage(id, title)`, `delete_montage(id)`: both return the updated list. These three are `gr.api` endpoints; `open_montage` and `regenerate` are events on the everyday page because they set its session state, which the next `/recut` and `/export` from the same client use.
  - Generate, Recut and Export keep their contract; generate/recut gain one output at the end: the montage id (`''` on `/lab`).
  - `regenerate(id, song, brief)`: a fresh `pipeline.generate()` with the row's media, the new song and brief (a new song can't be a recut); returns what generate returns and updates the row.
- **Basic auth.** A gallery lists personal photos to anyone with the share link, so the app launches with Gradio basic auth (`launch(auth=...)`, already there since 24.0): user `MONTAGE_APP_USER` (default `montage`), password from the Colab Secret `APP_PASSWORD`, which the bootstrap exports as `MONTAGE_APP_PASSWORD`. It covers every page and endpoint on the server. Without the secret, a `--share` app still runs and still saves montages, but the gallery endpoints (list, open, rename, delete, regenerate) refuse with a friendly `UserError` ("Set MONTAGE_APP_PASSWORD to see your montages"); on localhost without `--share` they work.

### 6.2 Stage 24.1b: React dashboard and editor on `@gradio/client`

- **Stack:** React + TypeScript + Vite in a new top-level `web/` folder. `@gradio/client` calls the named endpoints (sections 5 and 6.1), and its job/status events drive the progress display. No new backend code except serving the build.
- **Hosting and routes:** the built `web/dist/` is served by the same Colab VM and share link as the Gradio backend (same origin: no CORS, and the Spotify callback allowlist `*.gradio.live` / localhost stays the same). React owns `/` (dashboard), `/new` (the create card) and `/m/<id>` (editor); the Gradio everyday page moves to `/simple` as a fallback; `/lab` is unchanged. The mounting method (a static route plus SPA fallback on Gradio's FastAPI app, or similar) and how the React page passes basic auth (Gradio's login cookie on the same origin) are a half-day spike at the start of 24.1b. If either can't be done cleanly, that's trigger (a) in section 7.

```
Dashboard (/)                                  Create card (/new, over the dashboard)
+------------------------------------------+   +------------------------------+
| My montages                        [ + ] |   | New montage              [x] |
|                                          |   | [Connect Spotify]            |
| +--------+ +--------+ +--------+         |   | (o) Upload media ( ) Demo    |
| | thumb  | | thumb  | | thumb  |         |   | [ drop photos and videos ]   |
| | Title  | | Title  | | Title  |         |   | (o) Upload song  ( ) Demo    |
| | song   | | song   | | song   |         |   | [ drop a song ]              |
| | 0:52 . | | 0:48 . | | 0:55 . |         |   | > Pick a song for me         |
| | Dec 1  | | Nov 28 | | Nov 20 |         |   | > Advanced                   |
| |Exported| |        | |        |         |   | Director's brief (optional)  |
| +--------+ +--------+ +--------+         |   | [ ......................... ]|
+------------------------------------------+   |                  [ Generate ]|
                                               +------------------------------+
Editor (/m/<id>)
+--------------------------------------------------------------------------+
| < My montages   Title                                   [ Export 1080p ] |
| Song and brief      | +------------------------------+ | Director        |
| Now: "Song name"    | |                              | | editor's note   |
| (o) Upload ( ) Demo | |           video              | | notes history   |
| > Pick a song for me| |                              | | > The plan      |
| Director's brief    | +------------------------------+ |                 |
| [ ............... ] |  Tempo . Shots . Length . Dir.   |                 |
| [ Regenerate ]      |                                  |                 |
| Revise  pick a shot, keep or remove it, add a note, recut                |
| [storyboard strip ......................................................]|
| selected shot [Keep][Remove] | note box | Changes [Recut] Put back removed|
+--------------------------------------------------------------------------+
```

- **Dashboard (`/`):** tiles newest first: the first shot's thumbnail, title (rename inline), song name, length, date, "Exported" badge. Click opens the editor; Download when exported; Delete asks to confirm. Empty, it shows one large "+ New montage" button. The "+" button opens the create card.
- **Create card (`/new`):** a modal card over the dashboard with its own URL, so Back closes it. It holds today's Media panel: Connect Spotify, Upload media / Demo album with the photos and videos drop zone, Upload song / Demo song with the song drop zone, "Pick a song for me (Spotify)", Advanced (collapsed), then the optional Director's brief and Generate. Labels stay as today. Generate is disabled until there is media and a song. While generating, the card shows the stage name and progress and can't be dismissed except by Cancel (which cancels the Gradio event; a run that finishes anyway is saved and appears on the dashboard). When it's done, the editor opens on its own.
- **Editor (`/m/<id>`):** the same editor as the Gradio view: video with readout and Export 1080p, the Director column on the right (editor's note, notes history, The plan), and Revise below (storyboard, selected shot with Keep/Remove, note box, Changes, Recut, Put back removed shots). The left column is **Song and brief**: the current song, a way to switch it (upload, demo song, "Pick a song for me") and the brief, both prefilled from the row; **Regenerate** calls `regenerate` with the same media. Adding media isn't offered: start a new montage for that; Remove on a shot covers taking media out. One primary (red) button at a time: Recut, or Regenerate once the song or brief changed.
- **Spotify without the reload:** the sign-in opens in a popup, so the create card keeps its uploads. `docs/spotify/callback.html` passes the code back to its opener with `postMessage` to the exact app origin taken from `state`, and only for the hosts `spotify.safe_return_url` allows. The current redirect stays as the fallback when popups are blocked. This change is security-sensitive (open redirect, message origin) and is reviewed on its own.
- **Privacy carried over (CLAUDE.md section 11):** the Spotify token and listening data stay in the backend session (`gr.State`), never in the browser's localStorage/sessionStorage and never logged. Videos and thumbnails come only from paths `served_paths()` allows. Nothing new leaves the machine.
- **Look:** section 4's tokens. The team lab stays the Gradio page at `/lab`.
- Once `web/` exists, CLAUDE.md's repo map and README gain it, and CLAUDE.md's Drive subfolders gain `gallery/` and `uploads/`.

## 7. Stage 24.2: full switch (only on a trigger)

Stay on Gradio as the backend unless one of these happens:
- **(a) `@gradio/client` limits:** progress, uploads or video playback can't be done cleanly through it.
- **(b) Real users or scale:** more than a few people at once, accounts or login beyond Gradio's basic auth, or hosting off Colab.
- **(c) Team bandwidth:** someone has 3+ free days after the extension freeze. Never during the 2 weeks.

If triggered, the switch is a FastAPI app with endpoints wrapping `pipeline.generate` / `recut` / export and the gallery (section 6.1), a background job with a job id and progress (polling or server-sent events), uploads, video serving with the same allow/block rules as `served_paths()`, server-side session state holding the Spotify token in memory, login, and hosting plus a tunnel to the GPU. The React app from 24.1 switches its client calls. The pipeline doesn't change. A trigger and the decision to act on it go into PLAN Decisions first.

## 8. Screens

- **24.0:** designed for laptop width. At phone width, columns stack into one with no horizontal scroll (as far as Gradio's layout allows).
- **24.1b:** dashboard, create card and editor work fully on phones: upload from the camera roll, watch, revise, export.

## 9. Acceptance

E2e tests use **Playwright for Python** (`pytest-playwright`) under a new `e2e` marker in `pyproject.toml`, with synthetic media from `scripts/make_fixtures.py` only (public repo). They select by role, label or `elem_id`, never by Gradio's generated class names. Each stage runs against a local app with the pipeline stubbed, plus one full smoke run on Colab.

24.0:
- e2e: on `/`, Generate is disabled until media and a song are added. Upload fixtures, then upload a song, then Generate: the video appears, Revise and the Director column appear, Keep on a shot, then Recut: a new video appears.
- e2e: Export 1080p downloads an MP4.
- e2e: sample links show only when demo media exists.
- e2e: `/lab` shows the Lab tabs and Advanced; a run id from `/` reopens there.
- e2e: no horizontal scroll at 390 px width.
- `tests/test_app.py` (API contract) passes unchanged.
- Manual: Andrew and one teammate run the flow once on a real album on Colab; a screenshot of before/after goes in the PR (not committed).

24.1a (`tests/test_gallery.py`: pytest, pipeline stubbed, temp `DATA_ROOT`, the app launched in-process and driven with `gradio_client`):
- Generate on `/` (later `/simple`) saves one row with the brief, song and media; uploads are copied to `uploads/<user>/` by hash and the saved `Session` points at the copies; the same file twice is stored once.
- Nothing on `/lab` saves a row.
- `open_montage` after clearing the in-memory state (a recycled runtime) returns the first 11 generate outputs; Recut on it works.
- Recut and `regenerate` update the same row's latest run; the exported flag clears after a new cut.
- `rename_montage` and `delete_montage` work; delete keeps uploads another montage uses and never touches demo media.
- With `--share` and no `MONTAGE_APP_PASSWORD`, `list_montages` refuses with a `UserError`; with the password set, a request without credentials is refused.
- `tests/test_app.py` (API contract) and `tests/test_repo_hygiene.py` pass unchanged.

24.1b (Python Playwright against the React page, synthetic fixtures, pipeline stubbed):
- Spike result recorded in PLAN Decisions (how `web/dist` is served at `/`, `/new`, `/m/<id>`, and how the page passes basic auth).
- Without the password, the app and `list_montages` refuse.
- The empty dashboard shows "+ New montage".
- "+" opens the card at `/new`; Back closes it. Generate is disabled until media and a song are added; Generate shows progress in the card, then the editor opens on its own.
- Back on the dashboard, the new tile is there; rename and delete (with confirm) work.
- In the editor, switch the song and Regenerate: a new video plays and the same tile shows the new song.
- Keep or Remove on a shot, then Recut: a new video. Export 1080p downloads an MP4 and the tile shows "Exported".
- Popup Spotify sign-in: the code reaches the app and the card keeps its uploads; a message from another origin is ignored; with popups blocked, the redirect fallback still works.
- No token in browser storage (the e2e checks localStorage/sessionStorage after connecting).
- No horizontal scroll at 390 px width on the dashboard, card and editor.

## 10. Touchpoints with Track 4

- **One-click generate / optional brief:** already done in the pipeline. Step 3 keeps the brief optional.
- **Phase 23 "My montages" gallery:** folded into phase 24 as 24.1a (2026-12-01; Keshav confirms in the PR review). It follows the F5 decision (SQLite on Drive per `MONTAGE_USER`, written only by the app process) with two changes: basic auth instead of "no login", and uploads copied to Drive so a montage can be reopened. After 24.1b, the Gradio page at `/simple` gets a "My montages" link to the dashboard.
- **Story order (phase 17)** and any planner changes need no UI changes.
