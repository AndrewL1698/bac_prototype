# PLAN: phases, owners, current work, decisions

This is the plan of record. Progress history goes in `docs/LOG.md`; this file shows where things stand right now.

How to use it: claim a phase in **Current work** before starting (person, branch, start time), tick the box and clear your row when it is merged to `main`, and record any judgment calls under **Decisions**.

> **Now a 4-person, 2-week project (re-scoped 2026-11-07).** The product is an **automatic montage maker**: photos/videos in, a story-ordered montage with a song that fits their vibe out, in one click (brief and notes optional; no timeline editor). The MVP (phases 0-11) is done. The extension follows [`ROADMAP.md`](ROADMAP.md). Track owners are TBD.

## Goal and schedule

### Extension (4 people, 2 weeks = 10 working days; see ROADMAP.md)
Team: Andrew, Keshav, and two more, one per track (owners TBD). An ML cohort project: every learned model ships with a fallback and a RESULTS.md table, as in 9B/10A. ML priority: 1. song-vibe matching, 2. CUFED photo importance, 3. image-set <-> music contrastive model, 4. story/event ordering.
- **Days 1-3:** three song modes + tag/CLIP and mood vibe match; CUFED download + labels; contrastive dataset access (**go/no-go on day 3**); event segmentation; one-click generate with the brief optional.
- **Days 4-7:** MERT sentiment match + shortlist UI; CUFED ranker training; contrastive feature extraction + model code; coverage term; "My montages" gallery.
- **Days 8-10:** "why this song" + song-pick mini study; contrastive training + Recall@K; eval grid with the new components; DEMO.md v2; freeze.

**Cut in this order if time runs short:** 1. story/event coverage term (chronological ordering stays), 2. gallery, 3. contrastive model (ship the vibe fallback), 4. CUFED (keep the SumMe/TVSum ranker). Song-vibe matching and the three song modes are never cut.

### MVP (done 2026-10-27)
A live workshop demo of the AI music video editor in two days.
- **Day 1:** working app end to end using fallbacks only (no trained models, rule-based director).
- **Day 2:** LLM director, trained models, evaluation, demo prep.

**Never cut:** phases 0-8 and 9A (core pipeline, app, director).
**Cut in this order if time runs short:**
1. CUFED (10B)
2. Thumbnail contact sheet for the director
3. Extra ablations (keep full vs naive vs beat_random)
4. Pin/exclude buttons (notes still work)
5. Learned importance (10A; ship heuristic only)
6. MERT emotion head (9B; ship heuristic arousal)

## Tracks

### Extension tracks (4 people in parallel; owners TBD)

| Track | Scope | Week-1 deliverables | Owner |
|---|---|---|---|
| **1: Song vibe (F1, ML #1)** | three song modes (Spotify sign-in by release date, best vibe fit, full export) -> tag/CLIP and mood vibe match -> MERT sentiment match -> shortlist UI + "why this song" | three modes, release-date window, stage A vibe match | TBD |
| **2: Photo importance (ML #2)** | CUFED / ML-CUFED ranker + blend, personalization if time | download + label mapping, features | TBD |
| **3: Contrastive song model (ML #3)** | image-set <-> music contrastive model (CLIP + MERT, InfoNCE), Recall@K vs baselines, plug into song ranking | dataset access, go/no-go on day 3 | TBD |
| **4: Story + product (ML #4)** | event segmentation + coverage term, one-click generate (brief optional), "My montages" gallery, eval, DEMO.md v2 | event segmentation, optional brief | TBD |

The Beat This! mirror (half a day) goes to whoever finishes first.

### MVP tracks (two people in parallel; history)

| Track | Phases | Depends on |
|---|---|---|
| **A: pipeline and demo** | 0 (scaffold) -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 -> 8 -> 9A -> 11 (demo mode, DEMO.md) | nothing external |
| **B: data, models, evaluation** | 0 (downloads + smoke tests) -> 9B -> 10A -> (10B) -> 11 (eval grid, metrics, report) | 9B needs only the window helpers in `montage/music/emotion.py` (B writes them first, per spec 09). 10A feature extraction needs phase 3 merged; until then B writes download, label mapping, and training code. 11 eval needs 5-7 merged. |

Phase 0 is shared: whoever starts first builds the scaffold (config, types, paths, jobs, fixtures) and merges it fast; the other starts dataset downloads as soon as the job runner is on `main`.

Assign people to tracks here (proposed; swap if you prefer):
- Track A: Keshav (demoing, so owns the app and demo flow)
- Track B: Andrew

## Phases

Day 1
- [x] **0. Setup and Colab ops** (`spec/00_setup.md`) (merged 2026-10-26; downloads are Track B)
  - [x] scaffold: pyproject, requirements, config loader, paths, types, log, `test_repo_hygiene.py`
  - [x] job runner + status, `colab_bootstrap.py`, `smoke_models.py`
  - [x] fixtures generator; pytest green
  - [x] Colab connected, bootstrapped, GPU verified
  - [x] background downloads: DEAM (Hugging Face mirrors), SumMe/TVSum (Track B, 2026-10-27)
- [x] **1. Ingest and candidates** (`spec/01_ingest_candidates.md`)
- [x] **2. Music analysis**, heuristic emotion (`spec/02_music.md`)
- [x] **3. Visual features, tags, heuristic importance, dedup** (`spec/03_visual_features.md`, `spec/04_importance.md` heuristic part)
- [x] **4. Director: rule-based fallback + plan compilation** (`spec/05_director.md` sections 1-4)
- [x] **5. Slots, costs, beam search, EDL** (`spec/06_planner.md`)
- [x] **6. Render**: preview + export, framing, Ken Burns (`spec/07_render.md`)
- [x] **7. Pipeline + CLI** end to end on fixtures and one real album (`spec/08_app.md` section 1)
- [x] **8. Gradio app v1** (`spec/08_app.md` sections 2-4)

Day 2
- [x] **9A. LLM director**, notes/recut, pin/exclude, editor's note (`spec/05_director.md` sections 5-8, `spec/08_app.md` section 5)
- [x] **9B. DEAM emotion head** trained + plugged in (`spec/09_train_emotion.md`)
- [x] **10A. Importance ranker** (SumMe/TVSum) trained + plugged in (`spec/10_train_importance.md`) (merged 2026-10-27)
- [ ] **10B. (optional) CUFED**, only if 9A-10A are done and more than 4 h remain (skipped, see Decisions)
- [x] **11. Evaluation, naive-cut compare, demo mode, backups, DEMO.md, RESULTS.md** (`spec/11_eval_demo.md`)
  - [x] demo parts (Track A): demo mode, backups, Rate tab + vote analysis, DEMO.md (merged 2026-10-27; real-album prep run waits for the demo album)
  - [x] evaluation parts (Track B): eval grid, metrics, render check, report, RESULTS.md (merged 2026-10-27; the live vote runs at the demo)

Extension (2 weeks, see ROADMAP.md)
- [ ] **12. Song pick: three modes + vibe/sentiment match** (Track 1, Andrew; ROADMAP F1; `spec/12_songpick.md`)
  - [x] 12.1-12.7b: Spotify connect, three modes, suggestions, opt-in YouTube audio, app (Andrew; merged, PR #5)
  - [x] 12.8 vibe match, stage A: song tags vs the photos' CLIP embedding and mood (Andrew; PR #9)
  - [ ] 12.9 sentiment match from the song's audio (MERT head); 12.10 "why this song"
- [ ] **13. Per-shot render cache + Beat This! mirror** (ROADMAP items 6-7)
  - [x] per-shot render cache (Keshav; `spec/13_render_cache.md`; merged 2026-11-05, PR #1)
  - [ ] Beat This! mirror (whoever finishes first; spec TBD)
- [ ] **15. Photo-album importance (CUFED)** (Track 2, Shiven; ROADMAP item 2; `spec/15_cufed.md`)
  - [x] days 1-3: CUFED download, label mapping, features (PR #6)
  - [x] days 4-7: photo ranker trained, evaluated and deployed (PR #10)
  - [ ] days 8-10: personalization from Keep/Remove (PR #14; off by default)
- [x] **17. Story/event ordering** (Track 4; ROADMAP item 4; done on `phase-17-story-order`, PR): story order by default (spec 05) and a timeline term in the planner (spec 06); the event coverage term was not needed (see Decisions)
- [ ] **18. Eval v2 (slim): more albums, with/without brief, song-pick mini study** (Track 4; ROADMAP item 8; spec TBD)
- [ ] **22. Image-set <-> music contrastive model** (Track 3; ROADMAP F1 stage B; go/no-go on day 3; spec TBD)
- [ ] **23. "My montages" gallery** (Track 4; ROADMAP F5): folded into phase 24 as 24.1a (2026-12-01)
- [ ] **24. Simple everyday UI** (Andrew; ROADMAP F6; `spec/24_simple_ui.md`; Track 4 reviews)
  - [x] 24.0 Gradio cleanup: 3-step flow at `/`, team lab at `/lab`, calmer Print Table look
  - [x] 24.1a My montages backend (phase 23): saved montages, uploads kept on Drive, gallery endpoints, basic auth (Andrew; PR)
  - [ ] 24.1b React (TypeScript) dashboard + editor on `@gradio/client`, served from the same VM and share link
  - [ ] 24.2 FastAPI + React switch, only on a trigger in spec 24 section 7
- Dropped in the 2-week re-scope (2026-11-07): 14 temporal emotion (Andy's PR #8 merges it off by default; `spec/14_temporal_emotion.md`, `MUSIC_EMOTION.md`), 16 people-aware editing, 19 learned editing preferences, 20 9:16 and variable length, 21 FastAPI + timeline editor (partly back as phase 24, 2026-11-25).

## Current work

| Phase | Person | Branch | Started (ET) | Notes |
|---|---|---|---|---|
| 17. Story order (default on, timeline term; no coverage term) | Keshav | phase-17-story-order | 2026-11-08 | Track 4 (provisional, owners TBD); PR for review |
| Director: hard "no people" filter | Keshav | director-avoid-people | 2026-11-15 | PR for review |
| 13a. Beat This! mirror | Keshav | phase-13-beat-this-mirror | 2026-11-05 | PR #4; checkpoint cached on Drive; HF mirror upload pending (needs an HF write token) |
| 15. Photo-album importance (CUFED; spec 15_cufed.md) | Shiven | phase-15-personalize | 2026-11-10 | Track 2; days 1-3 merged (PR #6); days 4-7 merged (PR #10, photo ranker deployed: CUFED tau 0.305 vs 0.079); days 8-10: personalization (off by default), PR #14 |
| 12.9 sentiment match from audio (MERT head); then 12.10 "why this song" | Andrew | phase-12-sentiment | 2026-11-18 | Track 1 |
| 14. Temporal emotion model (outside the 2-week re-scope; see note above) | Andy | phase-14-temporal-emotion-pr | 2026-11-04 | PR open for review (2026-11-11); 14.1-14.4 done; GPU tests on the PR branch still to run; temporal head off by default |

## Decisions

(append: `YYYY-MM-DD | who | decision | why`)

- 2026-10-26 | Keshav | Output is 16:9 1080p; portrait/square media uses blurred-background fill; near-16:9 media is face-aware cropped when the crop loses <= 20% | demo looks consistent and never crops heads
- 2026-10-26 | Keshav | Director = user's free-text brief + notes, compiled by Claude (Haiku 5.5, structured outputs) into an EditPlan; rule-based fallback | user acts as director, system does the rest
- 2026-10-26 | Keshav | Colab bootstrap runs via `%run scripts/colab_bootstrap.py` (not `!python`) | Drive mount and Secrets only work inside the notebook kernel
- 2026-10-26 | Keshav | Colab Secrets are only released to cells run from the Colab UI, not to cells run remotely through colab-mcp. Bootstrap takes `--user` and keeps values a UI run saved in `/content/montage_env.sh` | remote runs time out on `userdata.get`
- 2026-10-26 | Keshav | Requirements: pin packages Colab does not ship (open_clip 3.3.0, gradio 6.30.0, anthropic 2.3.0, beat-this 1.1.0, scenedetect 0.7.2, ...); lower bounds for Colab-shipped ones; no opencv wheel (Colab ships opencv 5.0 with FaceDetectorYN) | pinning Colab's own packages forces reinstalls that break CUDA/numpy
- 2026-10-26 | Keshav | First requirements install runs as background job `pip_install` | keeps the bootstrap cell under ~25 s
- 2026-10-26 | Keshav | Repo-hygiene secret check matches a prefix plus a realistic token body (e.g. `sk-ant-` + 20 chars), not the bare prefix | CLAUDE.md itself mentions the prefixes
- 2026-10-26 | Keshav | CLIP ViT-L-14 with OpenAI weights loads with `force_quick_gelu=True` | open_clip's plain ViT-L-14 config omits QuickGELU; without it embeddings (and the LAION aesthetic head) are off
- 2026-10-26 | Keshav | Colab runtime is Python 3.13, torch 2.11/cu130, transformers 5.20; MERT-v1-95M fails to load under transformers 5.20 (smoke test). Track B: find a working transformers pin for MERT | recorded for 9B
- 2026-10-26 | Keshav | V-JEPA not used in v1 (no text alignment; photos dominate; tiny training set); possible later ablation | scope and timeline
- 2026-10-26 | Keshav | Exact duplicate files (same content hash) are skipped at ingest with a note; very short clips (<1 s usable) still give one candidate if >= 0.5 s | avoids wasting slots, keeps every clip usable
- 2026-10-27 | Keshav | Energy curves average frames in 0.5 s bins centered on each grid time; MusicProfile.tempo is the detected tempo before half/double adjustment (beat_mode says which) | aligns with centered emotion windows; BPM shown to users matches the song
- 2026-10-27 | Keshav | Tags and mood are computed from candidate embeddings at load time using cached text embeddings (one shared npz of CLIP text embeddings on Drive), not stored per asset | changing the tag vocabulary or mood prompts never re-runs the image encoder
- 2026-10-27 | Keshav | Dedup: inside a cluster, the first window of each video keeps the cluster and its other windows become singletons | guarantees windows of one video never share a cluster even in mixed clusters
- 2026-10-27 | Keshav | Rule-based vibe query is the brief minus its avoid/length clauses (not the raw brief) | the raw brief would pull CLIP toward things the director asked to skip
- 2026-10-27 | Keshav | Framing keeps max_crop_loss 0.2 (4:3 photos -> fill_blur, 2.2:1 video -> crop), contradicting spec 07's table on those two rows | the table is internally inconsistent; the PLAN decision wins until Keshav decides otherwise
- 2026-10-27 | Keshav | Video crop placement uses the candidate's face center from features, passed to the renderer as a side table (not in the EDL schema) | EDL schema stays unchanged
- 2026-10-27 | Keshav | App/CLI user errors raise gr.Error / exit 2 with the friendly message (spec said gr.Warning) | a Warning toast does not stop the handler or reach gradio_client, so the error path could not be tested
- 2026-10-27 | Keshav | Beat snapping uses error diffusion (remainder carried to the next shot, clipped to +/-0.5 in log2) | snapping to 1/2/4/8 alone made pacing changes below a factor of 2 invisible
- 2026-10-27 | Keshav | A whole-cut speed note shifts global pacing and every explicit section pacing by the same step; if the LLM revision leaves pacing unchanged, the rule step (+/-0.4) is applied | section pacing overrides global pacing, so a global-only change could leave the cut unchanged
- 2026-10-27 | Keshav | The live vote (eval/vote.py) and Rate tab are built with the demo parts of phase 11 (Track A); eval grid/metrics/report stay with Track B | the vote is part of the demo flow
- 2026-10-27 | Keshav | render.max_crop_loss raised to 0.25: 4:3 photos are face-aware cropped to fill the frame (supersedes the 20% rule above); 5:4 and taller keep the blurred fill | most phone photos are 4:3; full-frame looks better in the montage
- 2026-10-27 | Keshav | HDR videos render from a cached SDR proxy (built once in demo prep; originals used when no proxy exists); tonemapping otherwise happens after downscale/framing | per-frame full-resolution tonemapping made warm generate 49 s on an iPhone album; now 28 s
- 2026-10-27 | Keshav | Keshav takes over Track B (downloads, 9B, 10A, 11 evaluation) | Andrew is unavailable until the demo
- 2026-10-27 | Keshav | DEAM comes from public Hugging Face mirrors (audio: herrjyj/herrjyj-deam-assets DEAM_audio.zip; dynamic 2 Hz annotations: Rehead/DEAM_continuous_annotations, annotation columns only), validated against the DEAM layout | the official host cvml.unige.ch does not respond (from Colab or locally); no Kaggle credentials
- 2026-10-27 | Keshav | Optional app password via Colab Secret APP_PASSWORD (Gradio login, username montage); one-command start scripts/start_app.py waits up to 120 s for the link | anyone with a share link could otherwise use the app and the API key; the start cell is human-run, so a longer wait is fine
- 2026-10-27 | Keshav | MERT layer outputs are captured with forward hooks when transformers returns no hidden_states (5.20 with MERT's remote code); revision pinned to 12af15f | keeps the pinned model working across transformers versions
- 2026-10-27 | Keshav | SumMe/TVSum features run 8 videos per pipeline call with the ingest limits lifted; SumMe "Uncut_Evening_Flight" is damaged inside the published Zenodo archive (md5 verified) and is left out (74 of 75 videos) | one video per call was too slow for the session; the archive is the only source
- 2026-10-27 | Keshav | Ranker selection: best SumMe tau over {SumMe, TVSum, both} x {linear, MLP} in 5-fold CV by video (unless clearly worse on TVSum), then the blend alpha by the same CV: TVSum-trained MLP at alpha 0.75 | spec 10 picks by SumMe, the dataset closest to personal footage
- 2026-10-27 | Keshav | Eval set: two albums from a separate trip that is not in the demo album, split by capture time (`scripts/make_eval_set.py`); songs: the two demo songs plus the most energetic DEAM full song | held out from the demo album; no extra media needed
- 2026-10-27 | Keshav | Scarcity counts distinct shots (one per dup cluster, each video at most its non-overlapping windows), not candidates; in reuse mode a repeated dup cluster costs w_reuse per earlier use and is never adjacent | the first eval grid planned 47 cuts for 44 distinct shots, and reuse mode then filled them with near-identical photos (up to 69 duplicate pairs per cut)
- 2026-10-27 | Keshav | planner.w_dir 1.0 -> 0.6 | eval sweep after the scarcity fix: brief adherence 0.85 -> 0.84, mood coupling 0.23 -> 0.37, quality lift 0.00 -> 0.01
- 2026-10-27 | Keshav | The no_pairwise ablation is judged on mean adjacent CLIP similarity (new eval metric), not on mean similarity over all shot pairs | the pairwise term only scores neighbouring shots
- 2026-10-27 | Keshav | 10B (CUFED) skipped | optional; the learned ranker already beats the heuristic, and the remaining time goes to the demo
- 2026-10-27 | Keshav | A removal note that names a time ("lose the shot at 0:12") excludes the shot playing at that time in the current cut, also when Claude revises the plan (Claude's own exclude edits for that note are dropped) | Claude excluded the wrong shot in test_note_lose_shot; the cut knows exactly which shot plays when
- 2026-10-27 | Keshav | Beat This! tests skip when its checkpoint cannot load (host down, no copy on Drive); the synthetic-song BPM and peak-excerpt checks only run with Beat This! | librosa reads the synthetic song at half tempo, so those checks measure the missing model, not our code
- 2026-11-04 | Andrew | Project reframed as 4 people x 8 weeks following ROADMAP.md; track owners TBD; extension phases 12-21 listed as proposed | MVP is done; the extension needs ML depth
- 2026-11-04 | Andrew | Song pick (phase 12) only shortlists from the user's own Spotify export; the user supplies the audio; the fallback (period affinity) uses no network and no weights | Spotify provides no audio and its terms forbid syncing its content with video
- 2026-11-04 | Andrew | Song-pick track key is "artist|track" (lowercased), not the Spotify uri; capture dates (local) and history times (UTC) are compared as is | the same song has different uris on single and album; the time-zone error (< 1 day) is far below the 7-day padding
- 2026-11-04 | Andrew | Listening-history exports are personal data: never committed (hygiene test blocks Streaming_History*/StreamingHistory*/endsong* JSON), never logged except counts; tests use the synthetic history in scripts/fixtures_history.py | public repo
- 2026-11-05 | Keshav | Shot cache key leaves out the shot's slot and timeline position, so an unchanged shot that moves in a recut is reused | swaps and reorders are the common recut
- 2026-11-05 | Keshav | Shot cache lives on local scratch by default (`render.shot_cache.location: scratch`, LRU-pruned to `max_gb` 5); `drive` is an option | recuts run in the same runtime; writing every shot to Drive would slow cold renders
- 2026-11-05 | Keshav | The encoded song excerpt (AAC) is cached with the shots | it was ~3.4 s of the ~4.2 s fixed assembly cost, and most recuts keep the excerpt
- 2026-11-05 | Andrew | Song pick default flow is Connect Spotify (OAuth PKCE, scopes recently-played + top tracks only) -> shortlist -> opt-in YouTube audio (yt-dlp); the data export stays optional for photos older than about a year; upload stays the fallback | uploading an export plus the MP3 by hand was a poor experience
- 2026-11-05 | Andrew | YouTube audio fetch is off by default and runs only after a per-session opt-in click; Andrew accepts YouTube's terms and copyright risk for the class demo; yt-dlp has a lower bound, not a pin | YouTube changes break old yt-dlp releases; demo-only use
- 2026-11-05 | Andrew | Spotify redirect goes through a fixed GitHub Pages page (docs/spotify/callback.html) that sends the browser back only to *.gradio.live or localhost | share links change on every restart, and Spotify needs a fixed redirect URI
- 2026-11-05 | Andrew | Spotify Development Mode limits accepted: owner on Premium, at most 5 allowlisted users | extended quota needs about 250k monthly users
- 2026-11-04 | Andy | Temporal emotion (phase 14) is a BiGRU over each song's MERT window sequence with a skip from the per-window projection; loss MSE + pooled CCC + within-song (per-song-centered) CCC; trained on random 10-30 s crops; deployed to a separate `emotion_temporal.pt` only if it beats the smoothed window head on validation; the 9B head stays as the fallback | the window head cannot follow changes inside a song (arousal CCC per song about 0.1); a separate file keeps the 9B head as a working fallback
- 2026-11-04 | Andy | EmoMusic is not added to the emotion training data (ROADMAP item 1 listed it) | EmoMusic (MediaEval 2013, 744 songs) is already the 2013 part of DEAM: duplicate songs, and DEAM test songs could leak into training. PMEmo is the next dataset (phase 14.2)
- 2026-11-04 | Andy | Cached song analyses store the emotion model id (`temporal:`/`window:` + weights hash, or `heuristic`) and are recomputed when it changes; `MusicProfile.emotion_source` stays `mert`/`heuristic` | no schema change; deploying or retraining a head now invalidates stale analyses (before, only mert vs heuristic was compared)
- 2026-11-05 | Keshav | Beat This! checkpoint is fetched by our code (not torch hub): Drive copy, then torch hub cache, then `music.beat_this.sources` in order (pinned HF mirror first, authors' host last); every copy must match the sha256 in config; a failed load retries after `retry_s` instead of never | the authors' host was down for the whole demo and a failure used to stick for the life of the app
- 2026-11-25 | Andrew | Phase 21 partly back as phase 24 (ROADMAP F6): first a Gradio cleanup (3-step flow at `/`, today's full app as the team lab at `/lab`), then a React frontend on `@gradio/client` served from the same VM; a FastAPI backend only on a spec 24 trigger; the timeline editor stays out | everyday users see too many controls at once; the pipeline and its endpoints stay the same, so each stage is small and reversible
- 2026-12-01 | Andrew | Phase 24.1 redesigned: React owns `/` (dashboard of past montages), `/new` (a card with today's Media panel, the optional brief and Generate; progress in the card, then the editor opens) and `/m/<id>` (editor with a Song and brief panel to switch the song and Regenerate); Gradio's everyday page moves to `/simple`. Phase 23 gallery folded in as 24.1a: saved after the first Generate (not from `/lab`), one entry per montage always on its latest cut, brief/song/media in the gallery row (no `Session` change), uploads copied to `DATA_ROOT/uploads/<user>/` by hash, Gradio basic auth with `MONTAGE_APP_PASSWORD`. Still on `@gradio/client`; FastAPI stays trigger-only | a dashboard is the gallery, and nobody had claimed phase 23; saved montages must reopen after a runtime recycle; a list of personal photos needs a password on a public share link
- 2026-12-02 | Andrew | Repo renamed to `montage`: only URLs change (Spotify redirect URI, clone URLs); local paths like `/content/bac_prototype` stay | a rename of every path would touch everyone's notebooks for no gain
- 2026-12-02 | Keshav | `start_app.py` probes the gradio.live link and, if it does not answer, starts a Cloudflare quick tunnel (cloudflared 2026.11.2, `tunnel` job, retried on 429) and prints that link | Gradio share links were down for hours (504) while the app ran fine; Colab's own port proxy did not work either. Spotify sign-in stays gradio.live-only (no new redirect host)
- 2026-12-02 | Andrew | 24.0: Gradio multipage (`demo.route("Lab", "/lab", show_in_navbar=False)`; the page bar is hidden by CSS, so `/lab` is reached by its URL). Endpoint names must be unique across pages: `/` keeps `generate`/`recut`/`export`, the lab's copies are `lab_generate`/`lab_recut`/`lab_export`; the lab's runs share a `concurrency_id` with `/`, so one run of each kind at a time as before. Export downloads through a hidden `gr.File` plus a small JS click. The e2e tests drive the real pipeline on fixtures on Colab, not a stub | gradio 6.30's API; a stub would add code and still not run locally (no gradio/torch there)
- 2026-12-02 | Andrew | 24.1a gallery store is one JSON list per person (`DATA_ROOT/gallery/<user>.json`, atomic rewrite), not SQLite; uploads are kept as `uploads/<user>/<sha256>/<original name>` (not `<sha256>.<ext>`) with their file time; the gallery row keeps every session id (Regenerate starts a new one); auth stays as shipped (`MONTAGE_APP_USER`, default `montage`; Secret `APP_PASSWORD`) and, without a password on a share link, all gallery endpoints refuse, not only list/open | SQLite's locking and journal files are unreliable on Colab's Drive mount and a few rows need no database; ingest orders undated photos by file time, then by name, so hashed names would scramble the story order; delete must find every run and song a montage made; any id-taking endpoint on an open link could be guessed at
- 2026-12-02 | Andrew | 24.1a follow-ups from Keshav's review of #21: a YouTube song is not copied to `uploads/` (the montage points at `cache/youtube_audio/<id>.m4a`, matched by name and bytes because Gradio re-copies what it plays); `gallery.follow` reads the cut (EDL, session, cover) before taking the lock; gallery times are UTC-aware (older rows read as UTC); the gallery stays shared per `MONTAGE_USER` (documented, no code) | CLAUDE.md section 11 keeps fetched audio in its cache; a session rebuild after a recycle can take minutes and must not block list/rename/delete; Colab's clock is UTC and the dashboard should show local time; per-person logins are beyond Gradio basic auth (spec 24 trigger b)
- 2026-12-02 | Andrew | 24.1b built on integration branch `phase-24-react` (PRs A serving/backend, B screens, C Spotify popup target it) and merged to `main` only after a full test incl. a GPU run; React stays behind `app.react_ui: false` / `start_app.py --react`, so `/` is today's Gradio page until someone turns it on | a demo is close and today's app must not change under it
- 2026-12-02 | Andrew | 24.1b serving (spike passed): `react_app()` is passed as `demo.launch(_app=...)` (a private parameter; gradio is pinned and `tests/test_web_api.py` checks it): routes `/`, `/new`, `/m/{id}` serve `web/dist/index.html` (no-cache) and `/ui/*` the built files (Vite `assetsDir: "ui"`: Gradio owns `/assets`); Gradio adds its routes to the same app, so the everyday page moves to `/simple` (same code, `everyday_page()`) and `/lab` stays. The React sign-in form posts to Gradio's own `/login`; its cookie lets `@gradio/client` in on the same origin. On Colab `scripts/build_web.py` (job `web_build`) builds `web/`, downloading a pinned Node 22 when Colab's Node is older than Vite needs (20.19); a failed build starts the Gradio page instead | one origin keeps one sign-in cookie and the share link; no new server or port
- 2026-12-02 | Andrew | 24.1b adds a little backend after all (spec said serving only), all additive (every endpoint on main keeps its name and inputs, checked): a `cut` JSON output after the montage id on generate/recut/open/regenerate (storyboard shots with ids, thumbnails and why; readout; notes; plan), `recut_with(note, pins, excluded)` (the React editor keeps Keep/Remove in the browser and sends them with Recut), `app_info` (sample albums/songs, Spotify on, locked) and `cancel_run`. The song-pick endpoints keep their auto names (`on_sp_connect`, `on_sp_paste`, `on_sp_suggest`, `on_sp_use`), pinned in the test instead of renamed | the storyboard and readout only existed as Gradio component values (gallery, HTML) and Keep/Remove went through `gr.SelectData`; renaming would change main's API
- 2026-12-02 | Andrew | Cancel: Gradio can't stop a running handler (in the spike a cancelled Generate ran on and saved a montage), so `cancel_run` flags the browser session and the pipeline's progress callback raises `Cancelled` (a BaseException, so `except Exception` fallbacks can't swallow it) at the next step; nothing is saved. Uploads already copied stay (content-addressed, unused) | a cancelled GPU run would otherwise hold the queue for minutes and still appear on the dashboard
- 2026-12-02 | Andrew | 24.1b screens (shaped with the impeccable skill; briefs in `.impeccable/surfaces/web-src-pages-*.md`): dashboard tiles are white instant prints (Print Table), the state cell filled when exported; the create card is a native `<dialog>` at `/new` over the dashboard that Esc, the backdrop and Back can't close while a cut is being made; the editor opens at once (from the card with the cut in hand, from a tile with its cover, title and song) and reopens the montage when this tab's session holds another one; Keep/Remove live in the browser and go with Recut (`recut_with`), the Changes list is the difference to the last cut; one red button: Recut, or Regenerate once the song or brief differ (pending Keep/Remove don't carry over, and it says so); a montage that can't be opened goes back to My montages with the server's message | one look across both frontends; a dashboard of prints is the product's own metaphor; a long GPU run must not be lost to a stray Esc
- 2026-12-02 | Andrew | 24.1b frontend structure: shared components in `web/src/components/` (Print, Monitor + Readout, Progress, DropZone, SongPicker, ...) with one stylesheet on the tokens, pages add layout only; `api.ts` uploads each file once in batches of 4 (the card counts them, and Suggest songs and Generate reuse them); server Markdown (plan, song-pick notes) is rendered as React nodes, never as HTML; two backend additions, both additive and tested: `app_info` carries the song-pick modes and defaults, and `sp_suggest_montage(montage_id, ...)` suggests songs for a saved montage from its own media (the editor's Song and brief panel) | the screens share one vocabulary; server text can't inject markup; the editor has no uploads to suggest from
- 2026-12-02 | Andrew | 24.1b develops and tests on a laptop with no GPU: `tests/stub_pipeline.py` (moved from `test_gallery.py`, now also drops removed shots and reports progress) behind `scripts/dev_ui.py`, the Vite dev server proxying to it with `changeOrigin` off (otherwise Gradio hands the client the :7860 origin and the sign-in cookie is not sent). The React e2e tests run on the stub too; the real pipeline is checked once on a GPU (Keshav) before the merge to main. Supersedes the 24.0 note that a stub could not run locally | no GPU credits to spend on UI work; gradio installs without torch

## Setup checklist

Shared
- [x] Spec pack committed on `main` (Keshav, 2026-10-26)
- [x] Drive folder `montage_data` created in Keshav's My Drive with `demo/`, `demo/songs/`, `eval/albums/`, `eval/songs/`
- [x] colab-mcp registered for Claude Code at project scope: Keshav runs the `claude mcp add --scope project` command from `KICKOFF.md` step 4 and commits `.mcp.json` and `.claude/settings.json` (each person then approves the server once)
- [ ] `montage_data` shared with Andrew (Editor); Andrew adds a shortcut in My Drive

Keshav
- [x] Push access to the repo; local clone; `uv` installed
- [x] Colab Secrets: `ANTHROPIC_API_KEY`, `MONTAGE_USER=keshav`
- [x] Demo album in `montage_data/demo/<album>/`, songs in `montage_data/demo/songs/` (Summer Trip (picked), 2 songs; 2026-10-27)

Andrew
- [x] Local clone; `uv` installed
- [ ] Colab Secrets: `ANTHROPIC_API_KEY`, `MONTAGE_USER=andrew`
- [x] Eval: 2 albums in `montage_data/eval/albums/`, 3 songs in `montage_data/eval/songs/` (Track B; done by Keshav, 2026-10-27)

New dev 1 (name TBD)
- [ ] Push access to the repo; local clone; `uv` installed
- [ ] Colab Secrets: `ANTHROPIC_API_KEY`, `MONTAGE_USER=<name>`
- [ ] Drive shortcut to `montage_data` (shared as Editor)

New dev 2 (name TBD)
- [ ] Push access to the repo; local clone; `uv` installed
- [ ] Colab Secrets: `ANTHROPIC_API_KEY`, `MONTAGE_USER=<name>`
- [ ] Drive shortcut to `montage_data` (shared as Editor)
- 2026-11-07 | Andrew | Project re-scoped to 4 people x 2 weeks; ROADMAP.md rewritten; phases 14, 16, 19, 20, 21 dropped; new phases 22 (contrastive model) and 23 (gallery) | the group's timeline is 2 weeks, not 8
- 2026-11-07 | Andrew | The product is an automatic montage maker, not a video editor: one-click generate, the brief and notes/recut stay optional, no timeline editor | the premise is effortless storytelling from a set of photos and videos
- 2026-11-07 | Andrew | Song pick has three user-chosen modes: Connect Spotify (songs played in the past year whose release date is near the photos' median capture date), best vibe fit (ignore dates), full export upload (period affinity + vibe) | Spotify sign-in only reaches about a year back
- 2026-11-07 | Andrew | Release dates prefer the earliest release (MusicBrainz first-release-date) over Spotify's album date, and the release window widens when few songs qualify | Spotify dates are often remaster/compilation dates
- 2026-11-07 | Andrew | "Best vibe fit" ranks the user's own songs (recent plays, top tracks, export if given), not an open catalog | no catalog with usable audio; Spotify has no audio features for new apps
- 2026-11-07 | Andrew | ML priority: 1. song-vibe matching, 2. CUFED photo importance, 3. contrastive song model (go/no-go on day 3 on dataset access), 4. story/event ordering; cut order is the reverse, with the gallery cut after story ordering | all four are wanted; two weeks is tight
- 2026-11-07 | Andrew | "My montages" gallery: SQLite index + files on the shared Drive, written only by the app process, per MONTAGE_USER, no login; builds on the persisted Session json | simplest durable store on Colab; personal media never leaves Drive
- 2026-11-08 | Andrew | Mode "Songs from back then" (sign-in): eligible = past-year songs whose album release date falls in an age-scaled window around the photos' median date (asymmetric: `release.before_days_by_age`, after = 0.25 x before; widened until 5 songs), or songs actually played during the album (recent plays; the 4-week list for photos that recent); ranked by listening affinity, ties by release closeness | sign-in has no play dates older than the last 50 plays; the 1-year list made every pick "your top 5 of the year"
- 2026-11-08 | Andrew | Remaster/compilation dates are skipped by a name heuristic (`release.unreliable_words`, `album_type: compilation`); a MusicBrainz first-release lookup is deferred | keeps this PR small; MusicBrainz is 1 request/s
- 2026-11-08 | Andrew | "Best vibe fit" ships as a placeholder ranked by listening affinity, with a note; the stage A vibe match (tags -> CLIP text vs album CLIP/mood) is the next PR | keeps the YouTube and time-window fixes reviewable on their own
- 2026-11-08 | Andrew | YouTube on Colab: optional Colab Secret `YOUTUBE_COOKIES` from a spare Google account (raw or base64 cookies.txt), written to local VM disk (`/content/.yt_cookies.txt`, mode 600), never Drive or the repo (hygiene blocks `*cookies*.txt`); `deno` pinned for yt-dlp's YouTube challenges; when still blocked the app links to a YouTube search and asks for an upload | YouTube blocks cloud IPs; the cookies are a full Google login, so never a personal account
- 2026-11-08 | Andrew | Export mode uses the age-scaled listening window (`window_by_age_days`, widened up to `max_window_days` 365) instead of a fixed 7-day pad (`max_pad_days` removed) | the roadmap's "a month for last year, a season for 5 years ago"
- 2026-11-08 | Andrew | `start_app.py` switches to `--branch` first and then loads that branch's own bootstrap (re-running itself once if it changed) | a fresh runtime started on main ran main's bootstrap, which silently ignored new secrets such as SPOTIFY_CLIENT_ID
- 2026-11-11 | Andy | Temporal emotion head trained with a 2 s annotation lag (`--lag 2`) and deployed to `weights/emotion_temporal.pt`; the no-lag head is kept in `eval/emotion_temporal_lag0/` | lag study: the no-lag head reproduces the annotators' delay, so its curves trailed the music; at 2 s they lead the annotations by 2 s at little cost (DEAM arousal CCC per song 0.168 vs 0.177)
- 2026-11-11 | Andy | `music.emotion.use_temporal` defaults to false: merging phase 14 keeps the 9B head; switch on after a human side-by-side of montages | the edit comparison (14.4) showed no measurable gain and its metrics cannot decide; the temporal head changes 94% of shots
- 2026-11-11 | Andy | A temporal head that fails to load is remembered for the process; `emotion_model_id()` then names the window head | otherwise the cached analysis (window) never matches the wanted id (temporal) and the song is re-analyzed on every call
- 2026-11-11 | Andy | PMEmo 2019 comes from the Hugging Face mirror csdhbg/PMEmo2019 (checked against the official layout); songs with under 5 s of dynamic annotation are dropped (735 of 767 kept); PMEmo song ids are offset by 100,000 when combined with DEAM | official links are Google Drive/Baidu; very short curves give meaningless within-song CCC; both datasets number songs from 1
- 2026-11-11 | Andy | Phase 14 evaluation jobs write to their own folders (`eval/emotion_temporal_<tag>/`, `eval/emotion_lag/`, `eval/emotion_edit/`), never to the phase 11 grid files | keeps Keshav's phase 11 results intact
- 2026-11-08 | Keshav | Story order is the default: `plan.chronological` is true unless the brief asks for another order (rules: shuffle/mix it up/random order/...; the LLM prompt says the same) | the product promises a story-ordered montage in one click, and before this an empty brief gave no ordering at all
- 2026-11-08 | Keshav | Story order adds a timeline unary term (`planner.w_timeline` 4.0): slot j draws from the same fraction of the album by capture-time rank, on top of the pairwise `w_chrono` | the pairwise term alone only priced stepping back in time, so the beam raced ahead to strong late shots and jumped back: on 7 real album x song pairs the cut's Kendall tau against capture time stayed near 0 even at w_chrono 30; with w_timeline 4 it is 0.90 (rules plans) and 0.66-0.72 (Claude plans), mood coupling about 0.39 (0.71-0.77 with no story order, phase 11 full system 0.37)
- 2026-11-08 | Keshav | The LLM director adds segments only when the brief names a part of the song (intro, build-up, drop/peak, ending, a section) | with no brief or a generic one, Claude invented a per-section storyboard that pulled shots out of story order (Kendall tau 0.45 instead of 0.66 at w_timeline 4)
- 2026-11-08 | Keshav | No event coverage term (phase 17's second half is dropped) | with story order on, about 70% of an album's parts (split at gaps over 1 hour) get a shot and fewer than one part of 3 or more photos per album is missed; the misses are 1-2 photo moments
- 2026-11-10 | Shiven | CUFED sources are tried in order manual -> official -> hf mirror (`importance.cufed.sources`) on every run, each remote source in its own folder under `raw/` and reused once on disk (so an earlier mirror download never shadows a later official link or manual copy); `official_url` stays null until a person copies the "Download CUFED" link from the authors' page; the Hugging Face mirror `Shawn-Huang/CUFED-AlbumBench` is the fallback and, as of 2026-11-10, has images for the 133-album AlbumBench test split only (byu-vision/albumbench#2) | the authors' host is unreachable from the cloud workspace; the mirror's files match the layout read by two public loaders; 133 albums still beat SumMe+TVSum's 74 groups for CV
- 2026-11-10 | Shiven | The CUFED layout check requires `image_importance.json`; the "CUFED"/"CUFED5" sets used by super-resolution papers are rejected with a message | those are image patches without importance labels and are what a web search for "CUFED download" mostly returns
- 2026-11-10 | Shiven | One CUFED album = one pipeline call, never batched (unlike the 8-video batches in `extract_clip.py`) | ingest drops exact duplicate files within a call (a photo shared by two albums would vanish from the second) and the heuristic baseline is a z-score within the upload; one call per album reproduces both as the app sees them
- 2026-11-10 | Shiven | CUFED labels: y = min-max of the score over the album's photos on disk (re-normalized after ingest drops exact duplicates); albums with fewer than `min_photos` (10 = `ingest.min_assets`) photos or all-tied scores are dropped with a reason; duplicate photo ids in one album keep the first | same normalization as SumMe/TVSum within a video; tied albums carry no ranking signal
- 2026-11-10 | Shiven | The CUFED feature job writes an error `.skip.json` for a failing album and continues, but stops after `max_consecutive_failures` (10) in a row and deletes that streak's skip files; `--retry-errors` retries error skips | one unreadable photo must not end a multi-hour job, and a systemic failure (missing model) must not mark good albums as skipped
- 2026-11-10 | Shiven | The official CUFED download is gone: the authors' site times out (also from a browser) and the Google Drive file behind its "Data" link (found via the Wayback Machine) no longer exists. The Hugging Face mirror (133 albums with photos) is the main source. CUFED data follows the YFCC100M terms the original download required (no redistribution, no identifying people, attribution in results) | the only remaining copy; if it fails too, the 10A ranker stays deployed per the cut order
- 2026-11-10 | Shiven | Phase 15 evaluation is a new module `training/importance/evaluate_cufed.py`; `evaluate.py` stays as it is | the 10A numbers in RESULTS.md stay reproducible; the new module reuses `evaluate.rank01_within`/`ALPHAS` and `train.fit`, and draws the video folds exactly as `evaluate.folds` does
- 2026-11-10 | Shiven | The CUFED evaluation never writes the live ranker weights; it writes a report and `eval/importance_cufed/candidate.pt`, and `--deploy` makes the candidate live only if the decision says deploy (previous file kept as `.prev.pt`) | every teammate's app loads `weights/importance_ranker.pt`, so going live is a deliberate step after reading the report (10A's `evaluate.py` deploys at the end of every run)
- 2026-11-10 | Shiven | (selection part superseded on 2026-11-15, next lines) CUFED deploy rule: best held-out CUFED tau among (model, alpha) blends whose SumMe tau is within 0.03 of the deployed configuration's (spec 10's margin); deploy only if the per-album tau gain over today's ranker has a 95% bootstrap CI above 0 (`importance.cufed.eval.require_ci`) | 133 albums: an average gain alone can be noise, and the change reaches every app
- 2026-11-10 | Shiven | The CUFED baseline is the live ranker as is while it has never seen CUFED (today: TVSum-trained), else its configuration re-run in the same CV | a CUFED-trained live ranker scores in sample on the albums, which would make every candidate look worse
- 2026-11-15 | Shiven | Photos get their own ranker: `weights/importance_ranker_photo.pt` (`importance.photo_ranker_weights`) scores photo candidates when present, videos always use `importance_ranker.pt`, and without a photo ranker photos use the video ranker as before. `evaluate_cufed` chooses the photo ranker on held-out CUFED tau alone and `--deploy` only writes the photo file; the SumMe guard (`clearly_worse`) is removed | first run: CUFED-trained models rank photos about 4x better than the live ranker (tau 0.30 vs 0.08) but drop SumMe to about 0.10, so with one shared ranker the guard excluded them all and picked the live model at alpha 0.25, which dropped TVSum from 0.41 to 0.08 (the guard only checked SumMe). blend.py already ranks photos and videos separately, so separate rankers remove the trade-off and cannot make the videos worse
- 2026-11-17 | Shiven | Personalization (spec 15 section 6): per user, the sum and count of the CLIP embeddings of kept and removed shots per session (`DATA_ROOT/prefs/<user>.json`, newest 50 sessions); later cuts mix rank(final importance) with rank(cos to mean kept - cos to mean removed) within each modality, weight beta_max * n / (n + 10), nothing below 3 shots. Evaluation grids pass `plan_edit(personalize=False)` | a few vectors per user are enough for a Rocchio-style preference and cannot be turned back into photos; a weight that grows with evidence and is capped keeps a few clicks from overriding the ranker; evaluations must not depend on who runs them
- 2026-12-01 | Shiven | Personalization ships off (`importance.personalize.enabled: false`), and records nothing while off | everyone on one Colab share link is the same `MONTAGE_USER`, so one prefs file would mix all visitors' clicks and a live demo's cuts would depend on earlier visitors (Keshav, PR #14 review); on by default once the app has real per-user identity
- 2026-11-15 | Keshav | An avoid query that names people is a hard filter (face detected, or CLIP "a photo of people" vs "a photo" > 0.5), not only the soft avoid penalty; other avoid queries stay soft | on the Summer Trip album a "no people" brief still kept 12 of 34 shots with faces, with Claude's avoid queries as well as the rules'; the hard filter gives 0, same 51.5 s length (19 longer shots). The generic "a photo of X" contrast is not trusted for other X yet (it flagged 13 "dog" shots in an album with no dog tags)
- 2026-11-15 | Keshav | No Ken Burns: photos are still frames and panoramas get `fill_blur` instead of the `pan` sweep; config `render.kb_*` and `pano_aspect` removed; old EDLs with `kenburns` still render | product call (Keshav); a still photo also renders faster (one frame computed instead of one per output frame)
- 2026-11-15 | Keshav | The app loads CLIP in a background thread at start, and every album (not only demo prep) gets its HDR render proxies built in a background thread after ingest | the first generate after an app start spent 10-20 s loading CLIP (RESULTS, render cache); uploaded HDR albums paid tonemapping on every shot of every render
- 2026-11-10 | Andrew | 12.8 vibe match (stage A): song tags come from Last.fm (Colab Secret `LASTFM_API_KEY`; track tags, artist tags when a track has few) with MusicBrainz artist tags for the gaps (no key, 1 request/s, capped at 10 per Suggest); tags are cached in process memory only, never on disk | Last.fm has the richest mood tags; MusicBrainz keeps it working without a key; a tag list hints at what the user listens to
- 2026-11-10 | Andrew | Song valence/arousal from tags uses a hand-set lexicon (`configs/tag_mood.tsv`, about 100 mood + genre tags, Russell's circumplex), not a learned model or a third-party norms list | no labelled tag data; simple, inspectable, and the MERT head replaces it once audio exists (12.9)
- 2026-11-10 | Andrew | Album mood for song matching = tanh((mean raw CLIP mood-pole score - `album_mood_center`) / `album_mood_scale`), pooled per asset; the editor's batch z-scored visual mood is not used | the z-scored album mean is always about 0, so it cannot tell a party album from a calm one
- 2026-11-11 | Andrew | `album_mood_center` = the mean raw score of the demo + eval albums (valence 0.28, arousal -1.53), `album_mood_scale` valence 1.0, arousal 0.6 (RESULTS.md) | raw arousal is below 0 for every album (the calm poles fit ordinary photos), so a scale alone would call every album calm; only three travel albums so far, recalibrate when others exist
- 2026-11-10 | Andrew | Suggest songs runs the editor's ingest + feature path (cached), not a lighter CLIP-only pass | train/inference parity and a warm Generate afterwards
- 2026-11-10 | Andrew | Ranking: score = alpha * affinity + (1 - alpha) * vibe with `vibe.alpha_by_mode` (release 0.3, vibe 0.15, export 0.5; replaces `songpick.alpha`); the vibe is computed for the best 40 songs by affinity (release: the eligible songs, so eligibility is unchanged); untagged songs get the median vibe | listening still means "back then" in release/export; tag lookups are slow; a missing tag should not decide the rank
- 2026-11-17 | Andrew | `vibe_clip` and `vibe_mood` are rank-normalized over the scored songs before mixing (was: min-max CLIP, raw mood closeness) | the mood closeness stays in a narrow band (about 0.6-0.9), so with 50/50 weights CLIP decided the order, and min-max on 2-3 tagged songs turned a 0.001 cosine gap into 0 vs 1 (Shiven, PR #9 review)
- 2026-11-17 | Andrew | Album mood recalibrated on the 133 CUFED event albums + the demo and eval albums (`scripts/calibrate_album_mood.py`): `album_mood_center` {valence 0.03, arousal 0.55}, `album_mood_scale` {valence 1.53, arousal 2.18} (mean and std per album); supersedes the 2026-11-11 values | the travel-only calibration put museum, wedding and sports albums all at arousal ~1 (Shiven, PR #9 review); now event types spread out. Cost: travel albums read calmer (Summer Trip 'energetic' -> 'warm and calm'), accepted by Andrew
- 2026-11-18 | Andrew | The 2026-11-17 calibration stays after an app test gave Summer Trip and sedona_1 the same shortlist: all three of our albums are photos from one trip (CLIP cos 0.98; CUFED albums are 0.51-0.76 from Summer Trip), and CUFED event albums do get different songs (RESULTS.md). Centering the album CLIP embedding on the mean CUFED album was measured and not adopted | the CLIP term moved little with it (Spearman between our albums 0.96-0.98 -> 0.86-0.96); the mood term carries the album-to-album difference
- 2026-11-18 | Andrew | **Connect Spotify** sits at the top of the Media panel, above the uploads; the rest of song pick stays in its accordion | connecting reloads the page (Spotify sends the browser back), which dropped photos uploaded before it (found in the PR #9 app test). A no-reload popup flow is possible later but has more moving parts (opener lost across Spotify's pages, popup blockers)
- 2026-11-18 | Andrew | 12.9: the YouTube opt-in moves above **Suggest songs**; when ticked, Suggest fetches the best `sentiment.max_songs` (6) songs of the tag ranking, reads their mood with the MERT head (the editor's `analyze_song`, so the chosen song's Generate is warm) and re-ranks them; unticked, blocked, or no MERT head: the tag ranking as before | Andrew's call; the audio is the only song mood not guessed from tags, and fetching after the list is shown would need a second button
- 2026-11-18 | Andrew | Song mood for matching = mean head valence/arousal over the default excerpt, `tanh((raw - song_mood_center) / song_mood_scale)`, calibrated on the DEAM songs the head never trained on (`scripts/calibrate_song_mood.py`); no curve-shape term | the excerpt is what the montage plays; the head's outputs sit in a narrow band, the album-side problem from the PR #9 review; per-song moment-to-moment CCC is about 0.1, too weak for shape
- 2026-11-18 | Andrew | For songs with audio, the audio mood replaces the tag-lexicon mood (vibe = `w_clip` CLIP tag match + `w_sent` audio mood, rank-normalized over those songs); songs whose fetch fails keep their stage A vibe | the lexicon was a stand-in until audio exists (2026-11-10 decision); one blocked fetch must not sink a song
- 2026-11-18 | Andrew | 12.10 "why this song": one call to the director's LLM per Suggest, sending only track/artist names, song tags, song and photo mood words and the photos' top zero-shot tags (CLAUDE.md section 11 updated); the factual ranking reasons stay and move under "Details"; any failure shows them as before | Andrew's call; names make the line specific, listening data stays private
- 2026-11-18 | Andrew | The song-pick "mini study" is an offline table (tags vs audio vs both on the CUFED event albums and a fixed public song list), not a user study and not tuning data | no preference model to tune; it checks that the audio mood agrees with the tags and moves picks sensibly, and gives `w_sent` a basis

