# LOG: progress history

Append-only. Newest entries at the bottom. Never edit or delete someone else's entry. This file uses git's `union` merge driver (`.gitattributes`), so two people appending at the same time never get a merge conflict locally; if GitHub's web UI reports a conflict on a PR, keep both entries.

Write an entry when you finish a phase, hit a blocker, make a decision that affects the other person, finish a training/eval run, or end a session.

Format:
```
## YYYY-MM-DD HH:MM ET | <person> | phase <N> | branch <name>
- Done: what now works (be concrete: commands, tests passing)
- Next: the next step you or someone else should take
- Blockers: what is stuck and what is needed (or none)
- Heads-up: changes to shared contracts, config keys, data layout, Drive folders (omit if none)
- Results: key numbers from runs (omit if none)
```

---

## 2026-10-26 21:15 ET | Keshav | setup | branch main
- Done: Committed the spec pack: README (how to use the repo), CLAUDE.md (architecture, collaboration and logging rules, Colab procedure), KICKOFF.md (setup + start/resume prompts), docs/PLAN.md, docs/LOG.md, docs/RESULTS.md, docs/spec/ (phases 00-11 + schemas), configs/default.yaml, configs/tags.txt, .gitignore, .gitattributes. No code yet.
- Done: Created the shared Drive folder `montage_data` in Keshav's My Drive with `demo/`, `demo/songs/`, `eval/albums/`, `eval/songs/`.
- Next: Keshav: add Colab Secrets (ANTHROPIC_API_KEY, MONTAGE_USER=keshav), put the demo album and songs in Drive, register colab-mcp at project scope (KICKOFF.md step 4) and commit .mcp.json + .claude/settings.json, then open a local Claude Code session on the clone and paste the start prompt (Track A, Phase 0). Andrew: confirm Track B in docs/PLAN.md, accept the Drive share and add a shortcut, add Colab Secrets (MONTAGE_USER=andrew), install uv, read README and KICKOFF.md.
- Blockers: none.
- Heads-up: tracks proposed as Keshav = A (pipeline, app, demo), Andrew = B (data, training, eval). Swap in docs/PLAN.md if you prefer.

## 2026-10-26 22:30 ET | Keshav | phase 0 | branch phase-0-setup
- Done: Committed `.mcp.json` (colab-mcp, project scope) and `.claude/settings.json` (MCP timeouts) on main. On `phase-0-setup`: pyproject, requirements, `montage/{config,paths,types,log,jobs,cache,weights}.py`, `scripts/{run_job,job_status,colab_bootstrap,make_fixtures,smoke_models}.py`, CLIP + aesthetic loaders, tests (config, types roundtrip, atomic write, job runner, job namespacing, repo hygiene). `pytest -q` green locally (15 passed).
- Next: verify on Colab (bootstrap, fixtures, smoke_models), merge phase 0 to main, then phase 1.
- Blockers: colab-mcp connects, but its notebook-cell tools did not appear in this Claude Code session; the project-scope server shows "pending approval". Keshav to approve it / restart the session.
- Heads-up: Colab bootstrap now runs with `%run` (Drive mount and Secrets only work in the notebook kernel): `!git clone -q https://github.com/AndrewL1698/bac_prototype /content/bac_prototype 2>/dev/null` then `%run /content/bac_prototype/scripts/colab_bootstrap.py --branch <branch>`. Requirements install runs as background job `pip_install` when requirements.txt changes. Andrew: the job runner is on `phase-0-setup` until merged; downloads can start from that branch.

## 2026-10-26 23:20 ET | Keshav | phase 0 | branch phase-0-setup (merged)
- Done: Phase 0 merged to main. On Colab A100 (Python 3.13, torch 2.11 cu130, FFmpeg 6.1.1 with zscale/tonemap): bootstrap summary OK (branch, user keshav, GPU, CUDA, API key, shared Drive ok); `make_fixtures.py` writes all 21 fixtures + truth.json; `pytest -q` 16 passed; smoke: CLIP PASS, aesthetic PASS, Beat This! PASS (99% of beats within 30 ms on click_120), YuNet PASS, Claude API PASS (claude-haiku-5-5 structured output), FFmpeg PASS.
- Next: Keshav: phase 1 (ingest + candidates). Andrew: dataset downloads (DEAM, SumMe/TVSum) can start now; the job runner is on main.
- Blockers: MERT smoke FAIL under transformers 5.20 ("object of type 'NoneType' has no len()"); Track B to find a working pin (see PLAN Decisions). colab-mcp's notebook tools do not load in the Claude desktop app; Keshav's session drives Colab through a small local bridge built on the colab-mcp package instead.
- Heads-up: bootstrap is `%run scripts/colab_bootstrap.py --branch <b>` (see README). Colab Secrets cannot be read by remotely-run cells; run the bootstrap cell once from the Colab UI to save `ANTHROPIC_API_KEY`/`MONTAGE_USER` into `/content/montage_env.sh`. CLIP loads with QuickGELU (`force_quick_gelu=True`).
- Results: smoke {clip PASS (sims 0.27/0.31), aesthetic PASS (4.9/4.5), mert FAIL, beat_this PASS, yunet PASS, claude PASS, ffmpeg PASS}.

## 2026-10-26 23:45 ET | Keshav | phase 1 | branch phase-1-ingest (merged)
- Done: `montage.ingest` (probe with display sizes/rotation/HDR/EXIF dates, probe cache by content hash, count validation, duplicate-file skip), `montage.ingest.frames` (one FFmpeg pass per video: 2 fps analysis frames at 448 px, 15 fps motion pairs at 320 px, 360p proxy; HDR tonemap chain), `montage.candidates` (PySceneDetect on the proxy, 3 s / 1.5 s windows with edge trim and `src_max_end`, thumbnails, `build_media()` orchestrator). Phase 1 tests 12/12 pass on Colab; cold ingest + candidates of all 15 fixtures well under 30 s.
- Next: phase 2 (music analysis).
- Blockers: none.
- Heads-up: frames, thumbnails and proxies live on scratch (`/content/scratch/frames/<hash>/`, `thumbs/`); probe and scene results are cached on Drive under `cache/assets/` and `cache/scenes/`.

## 2026-10-27 00:20 ET | Keshav | phase 2 | branch phase-2-music (merged)
- Done: `montage.music`: load (librosa, FFmpeg fallback), beats (Beat This! `Audio2Beats` on GPU, librosa fallback with low-frequency downbeat phase, half/double mode), energy curves on the 2 Hz grid, structure (beat-sync MFCC+chroma, Foote novelty, peaks snapped to downbeats), emotion (heuristic arousal; MERT path ready), intensity, section labels, excerpt selection with hints, `build_profile` -> `MusicProfile`, `summarize`. Full analysis cached at `cache/music/<song_hash>.json` + `_grid.npz`. Phase 2 tests 17/17 on Colab, including Beat This! F >= 0.95 and librosa F >= 0.9 on 90/120/150 BPM clicks, both `song_sections.wav` boundaries, and a 3.5 min song analyzed in under 20 s.
- Next: phase 3 (visual features, tags, heuristic importance, dedup).
- Blockers: none.
- Heads-up (Andrew, 9B): `montage/music/emotion.py` already has the shared helpers from spec 09: `make_windows(y24, times)` (5 s windows centered on each time, zero-padded) and `mert_window_features(windows)` -> (n, 13, 768) fp16, plus an `EmotionHead` loader matching the spec-09 architecture (reads `state_dict` from `weights/emotion_head.pt`). Import them in `training/emotion/extract_mert.py`; change the head loader if your checkpoint format differs. Cached analyses are recomputed automatically once the head file exists (emotion_source changes to `mert`).

## 2026-10-27 01:10 ET | Keshav | phase 3 | branch phase-3-visual (merged)
- Done: `montage.features` (CLIP ViT-L/14 with parallel preprocessing and a Drive-backed text-embedding cache, LAION aesthetic, quality, Farneback motion + shake, YuNet faces, CLIP mood poles + batch combine, zero-shot tags, near-dup clustering) with per-asset per-frame caching at `cache/features/f1/<hash>.npz`; `extract()` returns a `Features` object (FeatureTable + candidate arrays + per-frame views for in/out). `montage.importance` (heuristic score, hard rejects with relaxation, per-modality rank blend, `ranker_features` + `Ranker.load` matching spec 10's checkpoint format). Phase 3 tests 13/13 on Colab plus 4 local importance tests.
- Next: phase 4 (rule-based director, plan compilation), phase 5 (planner).
- Blockers: none.
- Heads-up (Andrew, 10A): use `montage.importance.ranker.ranker_features(arrays)` for training features (arrays from `montage.features.extract.extract(...).arrays`, or the same keys from your own per-frame aggregation). `Ranker.load` expects `{type, state_dict, feat_mean, feat_std, blend_alpha, ...}` as in spec 10.
- Results: cold features for 60 photos + 20 videos x 30 s (420 candidates): 39.9 s on the A100 (target < 90 s); ingest + candidates for those 80 files: 28.3 s.

## 2026-10-27 01:20 ET | Keshav | phase 4 | branch phase-4-director (merged)
- Done: `montage.director.rules.plan_from_rules` (pacing/chronology/avoid/open/close/length parsing; vibe query = brief minus avoid and length clauses, plus tag words found in the brief), `montage.director.context` (song summary, media inventory, EDL summary, tag-vocabulary hint), `montage.director.apply.compile_plan` -> `Directives` (anchor -> section mapping, per-section pacing and mood, target arousal per slot, z-scored query relevance, director score matrix D (N x K), plan/UI excludes, must-include, pins), `montage.director.make_plan` (LLM hook for 9A, rules fallback recorded as `director:rules`). Spec 05 Day-1 tests (rules parse, anchor mapping, target arousal, D shape + exclude) pass.
- Next: phase 5 (slots, costs, beam search, EDL).
- Blockers: none.

## 2026-10-27 02:00 ET | Keshav | phase 5 | branch phase-5-planner (merged)
- Done: `montage.planning`: slot grid (intensity-driven beats per shot, section pacing, snap to 1/2/4/8 beats, min/max shot length, forced cuts at section boundaries with merge, scarcity lengthening calmest sections first, reuse mode), precomputed costs (importance, mood vs target arousal, valence when MERT, director D, infeasible short windows, photo terms, must/pin bonus, seeded Gumbel variety; pairwise repetition/same-source/visual-jump vs boundary contrast/chronology), vectorized beam search with all spec constraints (no reuse, dup clusters, max windows per video, no overlapping windows, photo band, must-include pruning) and reuse fallback, in/out point search, EDL with whole-timeline frame quantization, framing + Ken Burns decision (`render/framing.py`), per-shot reasons, baselines (naive, beat_random, greedy). 16 synthetic tests pass locally (incl. K=40, M=120, B=128 in well under 2 s; beam <= greedy; mood alignment; boundary contrast) and the real-fixture integration test passes on Colab.
- Next: phase 6 (render).
- Blockers: none.
- Heads-up: `render.max_crop_loss` stays 0.2 per the PLAN decision, so 4:3 photos (25% loss) get fill_blur and 2.2:1 video (19%) gets crop. Spec 07's framing table says the opposite for both, and no single threshold satisfies both; flagged to Keshav as a taste call. Local Windows test runs set `KMP_DUPLICATE_LIB_OK=TRUE` in `tests/conftest.py` (numpy MKL vs torch OpenMP clash).

## 2026-10-27 02:45 ET | Keshav | phase 6 | branch phase-6-render (merged)
- Done: `montage.render`: photo shots in Python (fill_blur composition at 1.15x, largest-16:9 face-centered base rect, smoothstep subpixel Ken Burns via warpAffine, panorama pans) piped as rgb24 to FFmpeg; video shots with seek + crop/native/fill_blur filter graphs, HDR tonemap chain, tpad to guarantee exactly n frames; identical libx264 settings (veryfast, yuv420p, 30 fps, timescale 15360) so `concat -c copy` works; song excerpt with fade-out; mux + ffprobe verification (video packets == frames, audio within 1 frame). Phase 6 tests 7/7 on Colab (framing table, exact shot frame counts incl. past-end tpad, fill_blur no black, rotated upright vs reference, Ken Burns monotonic zoom, scene-detected cuts at EDL frames +/- 1).
- Next: phase 7 (pipeline + CLI), phase 8 (Gradio app).
- Blockers: `montage_data/demo/` is empty: Keshav to add a demo album folder and songs for the phase 7 real-album check and the demo.
- Results: 40-shot render (1575 frames): preview 13.7 s (target < 25 s), 1080p export 22.0 s (target < 60 s).

## 2026-10-27 03:15 ET | Keshav | phase 7 | branch phase-7-pipeline (merged)
- Done: `montage/pipeline.py` (Session persisted under `sessions/`, in-process state with rebuild-from-cache, `analyze`, `make_plan`, `plan_edit` with systems full/naive/beat_random/greedy/no_learned/no_mood/no_pairwise/no_director/no_forced, `render_edl`, `generate`, `recut` with notes/pins/excludes, `export`), `montage/cli.py` (generate/recut/export, `--set`), run artifacts (plan.json, edl.json, meta.json, result.json, preview.mp4, curves.png, costs.png, storyboard.jpg), rule-based notes (`director/notes.py`: faster/slower overall or by part, more X, less/no X, "lose the shot at m:ss") and the editor's-note template (`director/editor_note.py`; LLM versions come in 9A). Phase 7 tests on Colab with every optional component off (rules director, heuristic emotion, librosa beats, heuristic importance): generate end to end, recut "faster" (pacing up, shots >= before), "lose the shot at 0:ss" removes that asset, 1080p export, 3-file upload -> friendly error.
- Next: phase 8 (Gradio app).
- Blockers: real-album timing check waits for Keshav's demo album in `montage_data/demo/<album>/` (+ songs in `demo/songs/`).
- Heads-up: new config key `music.use_beat_this` (default true; false = librosa only). Shared contract: `montage.pipeline` API as in spec 08 section 1 (`generate` returns RunResult; `session_for_run(run_id)` gives its Session).
- Results: fixtures cold generate (15 files, 50 s preview): ingest 3.1 s, features 13.4 s, music 4.2 s, plan 0.2 s, render 9.7 s.

## 2026-10-27 03:40 ET | Keshav | phase 8 | branch phase-8-app (merged)
- Done: `montage/app/gradio_app.py`: inputs (multi-file upload or demo-album dropdown, song upload or demo-song dropdown, brief, advanced: seed/length/excerpt start/thumbnail toggle/system), Generate, Export 1080p, preview player, honest status line (director/emotion/importance/beats fallbacks, shots, BPM), editor's note, readable plan + raw JSON, notes + Recut, storyboard gallery with why-this-shot and Pin/Exclude (applied on the next recut), Under-the-hood tab (curves with beats/sections/cuts, per-shot score bars, stage timings), Compare tab (naive cut beside the current cut). Queue with concurrency 1; user errors show as friendly gr.Error. Phase 8 tests on Colab via gradio_client: generate on a demo album returns a video + plan, recut "faster" raises pacing and records the note, 3 uploaded files -> "Need at least 10" error. App started as job `app`; `app.url` appeared in ~20 s.
- Next: Keshav: open the share link and try your own media + song. Me: phase 9A (LLM director, notes via LLM, editor's note, contact sheet), then demo parts of 11.
- Blockers: none for the app; `montage_data/demo/` still has no album/songs (needed for demo mode and backups in phase 11).
- Heads-up: `paths.load_colab_env()` no longer overrides variables already set in the environment (explicit env wins over `/content/montage_env.sh`).
- Heads-up (security): never commit share URLs (anyone with the link can use the app). The app serves files only from `runs/` and scratch thumbnails; `/content/montage_env.sh`, `sessions/`, `jobs/` are blocked (verified 403).
- Results: share link written to `montage_data/jobs/keshav/app.url` (not in the repo).

## 2026-10-26 23:05 ET | Keshav | session end | branch phase-9a-llm
- Done: Phases 0-8 merged to main (Day 1 goal: Gradio share link, upload media + song + brief -> beat-synced video with fallbacks only). Full write-up for Andrew: `docs/reports/2026-10-26_keshav_track_a.md`.
- Done: Phase 9A built on `phase-9a-llm` (Claude structured-output director, LLM notes, LLM editor's note, contact sheet, error-diffusion beat snapping). 14/15 acceptance checks pass on Colab. Untested phase 11 demo drafts (`demo_mode --prepare`, `eval/vote.py`) are on `wip-phase-11-demo`.
- Next: fix "faster -> more shots" (Claude raised pacing 0 -> 0.3; the cut stayed at 32 shots), merge 9A, then the demo parts of 11.
- Blockers: `montage_data/demo/` has no album/songs yet (Keshav). MERT does not load under Colab's transformers 5.20 (Track B, 9B).
- Heads-up: the times on tonight's phase 1-8 entries above were estimated and ran ahead of the clock (some say 2026-10-27). All of that work happened on 2026-10-26 between about 21:30 and 23:05 ET.

## 2026-10-27 11:45 ET | Keshav | phase 9A | branch phase-9a-llm (merged)
- Done: Claude director (`director/llm.py`, `schema.py`, `prompts.py`): `claude-haiku-5-5` with structured outputs (`messages.create` + `output_config` json_schema from `anthropic.transform_schema`, effort low), enum lowercasing, repair (unknown ids dropped, pacing/energy clamped, length 0 or 45-60, <= 6 queries of <= 8 words), one retry then rules. LLM notes (`revise_from_llm`) and LLM editor's note (`note_from_llm`); optional thumbnail contact sheet (only when `director.send_thumbnails` / the app toggle is on). Pins/excludes already wired through `recut`.
- Done: two fixes for "faster" notes. (1) Error-diffusion snapping in `planning/slots.py`: shots still snap to 1/2/4/8 beats, but the average follows pacing smoothly. (2) A whole-cut speed note moves global pacing AND every explicit section pacing (in the rules and in Claude's revise instructions), with a guard that applies the rule step if Claude leaves pacing unchanged. Root cause on the test album: Claude had set intro/outro pacing -0.5 from "slower at the start", which overrides the global value.
- Done: tests on Colab 17/17: mocked fallbacks (timeout, refusal, max_tokens, bad JSON, wrong-case enums), 3 live briefs valid, plan source llm + LLM editor's note, "faster" 36 -> 39 shots, "lose the shot at 0:05" removes that asset, pin forces inclusion.
- Next: phase 11 demo parts (branch `wip-phase-11-demo`: demo mode, Rate tab, DEMO.md).
- Blockers: `montage_data/demo/` still empty (needs Keshav's album + songs).

## 2026-10-27 12:10 ET | Keshav | phase 11 (demo parts) | branch wip-phase-11-demo (merged)
- Done: `montage/app/demo_mode.py` (`--prepare` warms song and album caches; per album generates + exports a 1080p backup and a naive-cut backup to `demo/backups/`; pre-renders the vote pair to `demo/vote/` + `pairs.json`; times a warm generate; prints a readiness checklist: GPU, Claude key, emotion/ranker weights, Beat This! checkpoint, backups, vote pairs, warm time, app URL). Per-album `brief.txt` and optional `song.txt`. `montage/eval/vote.py` (one CSV per user under `eval/votes/`, exact binomial test, Wilson 95% interval, `python -m montage.eval.vote --analyze`). App Rate tab (Load a pair, left/right order randomized, Left better / Tie / Right better, one vote per loaded pair, live tally). `docs/DEMO.md` run-of-show with the app's real button names, pre-demo checklist, and fallback table.
- Done: Beat This! checkpoint is now cached on Drive (`weights/beat_this-final0.ckpt`) after any successful download and preferred on load; a load failure is remembered per process.
- Tests on Colab: demo prepare on the fixture album (backups + vote pair written, warm generate 16.7 s < 30 s), vote analysis (15/5/2 -> 0.75, correct binomial p), Rate tab via gradio_client, plus the earlier app tests.
- Next: Keshav: put the demo album + songs on Drive, then run `demo_mode --prepare` as a job and start the `app` job (see docs/DEMO.md). Track B: eval grid, metrics, report (spec 11 sections 1-4) and RESULTS.md.
- Blockers: Beat This! checkpoint host (cloud.cp.jku.at) returned HTTP 500 today, so fresh runtimes use librosa beats until it recovers once (then the Drive copy is used forever). `montage_data/demo/` still empty.
- Heads-up (Andrew): `montage/eval/vote.py` is in place (spec 11 section 5); the eval grid/metrics/report modules in `montage/eval/` are still yours.

## 2026-10-27 12:30 ET | Keshav | render config | branch render-crop-025 (merged)
- Done: `render.max_crop_loss` 0.2 -> 0.25 (Keshav's call), so 4:3 phone photos (25% loss) are face-aware cropped to fill the 16:9 frame instead of sitting on a blurred background. 5:4 and taller still get the blurred fill; 2.2:1 video is cropped. Framing table, planner and render tests updated (incl. a 4:3 photo crop shot with exact frame count) and pass on Colab.
- Next: run `demo_mode --prepare` once the demo album and songs are on Drive.
- Blockers: none.
- Heads-up: config value change only (`render.max_crop_loss: 0.25`); spec 07's table row "2.2:1 video -> fill_blur" still differs (it is cropped; 19% loss).

## 2026-10-27 13:20 ET | Keshav | session end | branch hdr-speed (not merged)
- Done: demo media is on Drive. Keshav's full album now lives at `montage_data/demo_source/Summer Trip` (219 items, moved out of `demo/`, untouched); the demo album is `demo/Summer Trip (picked)` (60 items: 40 photos + 20 videos, 261 s of video, Dec 22-28), made with the new `scripts/pick_subset.py` (longest clips up to 60 s + photos spread over time). Songs: `demo/songs/Life is a Highway.mp3` (4:36) and `Calm - Spring Wilderness (4m30 cut).mp3` (a 4:30 cut with fade-out; the 90-min original is in `demo/songs_full/`). Album folders may now keep media in subfolders (on main).
- Done: `demo_mode --prepare` ran on the album: 1080p backup + naive backup in `demo/backups/`, vote pair in `demo/vote/`. Cold generate: features 25 s, Claude director 4.8 s, plan 0.7 s, render 41.9 s; 1080p export 53 s.
- Blocker: warm generate is 48.9 s (target < 30 s). Profiling shows the 8 iPhone HLG HDR clips dominate (1.7-2.3 s per shot vs ~1 s SDR; tonemapping + 10-bit HEVC decode). Tonemapping after framing (on branch `hdr-speed`) cut render 38.9 -> 32.4 s. Next fix, pushed but NOT yet verified on Colab (same branch): SDR render proxies per HDR clip (`montage/render/proxy.py`, cached at `cache/proxies/<hash>_v1.mp4`, built by demo prep), plus a crop filter written relative to the input size. Next session: run `tests/test_render.py` on Colab, rerun `demo_mode --prepare` (builds proxies), check warm generate < 30 s, then merge `hdr-speed`.
- Blocker: the Beat This! checkpoint host (cloud.cp.jku.at) is still returning HTTP 500, so beats use librosa until one download succeeds (the checkpoint is then cached on Drive).
- Heads-up: none for Track B.

## 2026-10-27 14:00 ET | Keshav | 11 demo polish | branch hdr-speed (merged)
- Done: HDR speed-ups for iPhone HLG clips. (1) Analysis frames tonemap after fps + downscale, so a 40 s HDR clip extracts in seconds instead of ~90 s. (2) New `montage/render/proxy.py`: every HDR video gets a tonemapped SDR H.264 proxy (short side <= 1080, GOP 15), built once by `demo_mode --prepare` and cached on Drive at `cache/proxies/<hash>_v1.mp4`; renders use the proxy when present, else the original with tonemap after framing. (3) The crop filter is written relative to the input size (`iw`/`ih`), so it fits proxies and originals alike. Tests on Colab: 22/22 render + ingest, including HDR shots, HDR proxy render, relative crop.
- Results (Summer Trip (picked), 60 items, 8 HDR clips): 8 proxies in ~3 min (one-time); preview render 41.9 -> 21.8 s; 1080p export 53 -> 32 s; **warm generate 48.9 -> 28.0 s (target < 30 s)**. Readiness checklist green except optional weights (Track B) and the Beat This! checkpoint (host still HTTP 500; librosa beats in use).
- Next: start the app from main; demo is ready (see docs/DEMO.md).
- Blockers: none for the demo. Beat This! host down (fallback works).
- Heads-up: new cache folder `cache/proxies/` on Drive (about 0.7 GB for this album).

## 2026-10-27 14:45 ET | Keshav | app polish + Track B takeover | branch app-start (merged)
- Done: optional app password: Colab Secret `APP_PASSWORD` -> `MONTAGE_APP_PASSWORD` (written to `/content/montage_env.sh` by the bootstrap, never logged) -> Gradio login (username `montage`, override with `MONTAGE_APP_USER`). One-command start: `%run scripts/start_app.py` bootstraps, waits for requirements, stops the running app (`jobs.stop`, new `scripts/job_stop.py`), starts the `app` job and prints the link. `pid_alive` now treats zombies as dead. Tests on Colab: password required (unauthenticated client refused, authenticated client works), job stop, app tests.
- Done: Keshav takes over Track B (Andrew is unavailable until the demo): dataset downloads, 9B, 10A, 11 evaluation. Recorded in PLAN.
- Next: DEAM + SumMe/TVSum downloads, then 9B and 10A training, then the eval grid.
- Blockers: the official DEAM host (cvml.unige.ch) does not respond; using public Hugging Face mirrors instead (see PLAN Decisions).
- Heads-up (Andrew): Track B is now being done by Keshav's session; please do not start the same phases without checking PLAN "Current work".

## 2026-10-27 15:40 ET | Keshav | phase 9B | branch track-b (merged)
- Done: DEAM downloaded from public Hugging Face mirrors (official host down): 1,802 songs with audio and 2 Hz valence/arousal annotations (15-45 s). MERT-v1-95M pinned to revision 12af15f; under transformers 5.20 its forward returns no hidden states, so `mert_window_features` records the 13 layer outputs with forward hooks. `training/emotion/{download_deam,extract_mert,dataset,train,evaluate}.py`; 1,802 feature shards in 6.6 min; training with early stopping (best epoch 1), evaluation vs predict-mean and a best-layer ridge probe; head deployed to `weights/emotion_head.pt` (shared head definition `montage.music.emotion.make_head`, so training and inference cannot drift).
- Results: test CCC valence 0.738 / arousal 0.821 (ridge probe 0.707 / 0.818, predict-mean 0); full songs 0.383 / 0.525 (probe 0.419 / 0.543). Per-song arousal CCC about 0.1. Spot check: arousal rises in the loud middle section of `song_sections.wav` (-0.37 -> 0.25 -> -0.22); flat on a volume-only click track (MERT normalizes loudness).
- Next: 10A (SumMe/TVSum archives extracting), then 11 evaluation.
- Blockers: none.
- Heads-up: new weights are live: `weights/emotion_head.pt`. Every app now reports `Emotion: MERT` and recomputes cached song analyses once (their emotion_source was heuristic). New config key `music.emotion.revision`.

## 2026-10-27 15:20 ET | Keshav | session end (Track B in progress) | branch track-b (not merged)
- Done: 9B merged to main (emotion head live in weights/). On branch track-b (pushed, not merged): 10A code (h5 label mapping, pipeline window features, RankNet, 5-fold CV, selection, deploy) and 11 evaluation code (metrics, run_grid, render_check, report + figures); local tests green. SumMe/TVSum extracted: 24 SumMe + 50 TVSum videos; SumMe "Uncut_Evening_Flight" is damaged inside the published Zenodo archive (download md5 matches Zenodo), so 74 of 75 videos are mapped.
- Running: Colab job vsum_feats (python -m training.importance.extract_clip), features for the 74 videos; resumable per video if the runtime is recycled.
- Next: after vsum_feats, run the rank_train job (python -m training.importance.evaluate) to cross-validate and deploy the ranker; build the eval set (2 albums from the unused demo_source/Summer Trip items, 3 songs); run eval_grid and render_check; fill docs/RESULTS.md; merge track-b; rerun demo prep.
- Blockers: none.
## 2026-10-27 18:15 ET | Keshav | phase 10A, 11 | branch track-b
- Done: 10A: SumMe/TVSum window features through the app's own pipeline (8 videos per pipeline call, resumable): 74 of 75 videos (SumMe "Uncut_Evening_Flight" is damaged inside the published archive), 9,175 labeled 3 s windows. RankNet trained and evaluated with 5-fold CV by video; the chosen model (TVSum-trained MLP, blend 0.75 learned + 0.25 heuristic) is deployed. RESULTS.md ranker section written. 11: eval set built with `scripts/make_eval_set.py` (two held-out albums, not part of the demo album, split by capture time; three songs: calm, upbeat, and the most energetic DEAM full song). Eval grid done: 2 albums x 3 songs x 3 seeds x 9 systems = 162 EDLs, Claude plans, librosa beats; report and figures in `montage_data/eval/`.
- Results: ranker Kendall tau SumMe 0.170 / TVSum 0.407 (heuristic 0.123 / -0.018, aesthetic only 0.136 / 0.015). Grid, full vs naive: beat hit 100% vs 27%, pace coupling +0.68 vs +0.11, mood coupling +0.23 vs +0.03, director adherence 0.96 vs -0.04. Ablations: no_mood drops mood coupling to -0.04; no_forced drops boundary hits to 0.92; no_director drops adherence to -0.10 but raises mood coupling to 0.69 and quality lift to +0.079 (full: +0.007); no_learned and no_pairwise show no clear effect on their own metrics. Director-weight check: `planner.w_dir` 0.15 gives adherence 0.58, mood coupling 0.66, quality lift +0.063, so the brief terms trade off against mood and importance (all sweep values in `logs/keshav/wdir_sweep.log`; ad hoc script, not in the repo).
- Next: render check job (`python -m montage.eval.render_check`); RESULTS.md editor-evaluation table and takeaways (and decide whether to lower `planner.w_dir`); Colab GPU/media tests on track-b; merge track-b to main (PLAN ticks for 10A and the 11 evaluation part, README); rerun demo prep with the new ranker (backups, vote pair, warm timing) and restart the app.
- Blockers: none (the Beat This! checkpoint host is still down, so the grid used librosa beats).
- Heads-up: new weights are live: `weights/importance_ranker.pt`. Apps load it on restart and blend it 0.75 learned + 0.25 heuristic; `montage/importance/` is unchanged from main, so main's app uses it too.

## 2026-10-27 19:03 ET | Keshav | phase 10A, 11 | branch track-b (merged)
- Done: 11 evaluation finished. Render check (6 full cuts, PySceneDetect): precision 0.986, recall 0.995; the 3 unmatched detections are inside video shots. The first eval grid exposed a planner bug: scarcity counted candidates, so an album with 44 distinct shots (burst photos) got 47 cuts, and reuse mode then filled them with near-identical photos (46-69 duplicate pairs per cut). Fix: scarcity counts distinct shots (`planning.distinct_shots`: one per dup cluster, each video at most its non-overlapping windows), and reuse mode charges `w_reuse` per earlier use of a cluster and never puts two shots of one cluster back to back; two regression tests. `planner.w_dir` 1.0 -> 0.6 (Keshav's call from the sweep). Eval: new metric `mean_adjacent_cos` (target of the no_pairwise ablation), render check lists unmatched detections, report quotes the deployed ranker blend. RESULTS.md editor table, sweep and takeaways written; PLAN (10A and 11 ticked, 10B skipped, decisions) and README updated.
- Results: full vs naive: beat hit 100% vs 27%, pace coupling +0.66 vs +0.11, mood coupling +0.37 vs +0.03, brief adherence +0.84 vs -0.04, near-duplicate pairs 0. Every ablation hurts its own target metric (mood 0.37 -> 0.00 without the mood term, adherence -0.97 without the director term, 14% of section boundaries missed without forced cuts, quality lift +0.014 -> -0.002 without the learned ranker, adjacent similarity 0.638 -> 0.653 without pairwise terms). w_dir sweep: 1.0 / 0.6 / 0.3 / 0.15 -> adherence 0.85 / 0.84 / 0.79 / 0.59, mood 0.23 / 0.37 / 0.52 / 0.68.
- Next: Colab GPU/media tests, merge to main, rerun demo prep with the learned ranker and the fixed planner, restart the app.
- Blockers: none.
- Heads-up: planner behaviour changed on main: cuts are lengthened when an album has few distinct shots (the demo album has 57, so cuts above 51 shots now get longer calm sections), and `planner.w_dir` is 0.6. New eval row key `mean_adjacent_cos`; `render_check.json` rows gain `extra`.

## 2026-10-27 19:29 ET | Keshav | session end: 10A and 11 merged, demo ready | branch main
- Done: Colab tests on track-b: 132 passed, 4 skipped (3 Beat This!: its checkpoint host is down and no copy is on Drive; 1 opt-in timing test). Fixed on the way: a removal note that names a time ("lose the shot at 0:12") now always excludes the shot playing then, also when Claude revises the plan (Claude had excluded the wrong shot); the editor's note logs why it falls back; Beat This!-dependent test checks skip when the model cannot load. track-b rebased and fast-forwarded into main; remote track-b deleted. Demo prep rerun on main with the learned ranker and the fixed planner: backup and naive backup for Summer Trip (picked), vote pair, 8 HDR proxies, only fallback beats:librosa, warm generate 29.8 s (target < 30 s; was 28.0 s). App restarted (link printed in Colab and saved to jobs/keshav/app.url; password off).
- Next: the demo. Optional: add the APP_PASSWORD Colab Secret and rerun the start cell. Warm generate sits right at the 30 s target. Beat This! comes back by itself if its host recovers (the checkpoint is then copied to Drive).
- Blockers: none.
- Results: see the 19:03 entry above and docs/RESULTS.md.

## 2026-10-27 19:39 ET | Keshav | app password on | branch main
- Done: APP_PASSWORD Colab Secret added; app restarted with the start cell and login is enforced (username `montage`; unauthenticated config/API requests get 401). New link printed in Colab and saved to jobs/keshav/app.url.
- Next: the demo.
- Blockers: none.

## 2026-10-28 10:30 ET | Keshav | maintenance | branch main
- Done: the start cell now refuses to start the app when Google Drive is not mounted (it used to start on an empty local folder, so the demo album and song pickers were empty) and moves aside a stray local /content/drive folder before mounting.
- Next: rerun the start cell on a fresh runtime and approve the Drive pop-up.
- Blockers: none

## 2026-10-29 ET | Andrew | planning (8-week extension proposal) | branch main
- Done: reviewed the pipeline and wrote a DRAFT roadmap proposal in `docs/ROADMAP.md`: 10 pipeline weaknesses with fixes, new features (Spotify-history song picking with an image-set <-> music contrastive model, people-aware editing, learned editing preferences, timeline editor last), and a 4-track x 8-week schedule. No code changes.
- Next: team review of `docs/ROADMAP.md` (Keshav + the two new devs); agree on track owners, then move phases into PLAN.md and write specs.
- Blockers: none
- Heads-up: proposal only. Nothing in ROADMAP.md is claimed or agreed yet; PLAN.md is still the plan of record.

## 2026-11-04 ET | Andrew | planning (4-person, 8-week reframe) | branch main
- Done: `docs/PLAN.md` and `CLAUDE.md` reframed from the 2-person, 2-day demo to a 4-person, 8-week project following `docs/ROADMAP.md`. In PLAN.md: an Extension schedule and cut order, a 4-track table (owners TBD), proposed phases 12-21 (specs TBD), a Decisions entry, and setup checklists for the two new devs. The MVP sections are kept as history. In CLAUDE.md: the team description and wording for multiple collaborators; the output contract (16:9, 45-60 s, cuts only) is unchanged.
- Next: the team agrees on track owners and the phase list, then writes `docs/spec/12_songpick.md` and the other phase specs.
- Blockers: `montage_data` not yet shared with Andrew; Andrew's Colab Secrets not set.
- Heads-up: plan-of-record framing changed (4 tracks, phases 12-21 proposed). No contract, config, or data layout changes.

## 2026-11-04 ET | Andrew | phase 12 | branch phase-12-songpick (pushed, not merged)
- Done: claimed phase 12 (song pick, Track 1), provisional until the team agrees on ROADMAP.md. Wrote `docs/spec/12_songpick.md`. On the branch: the non-learned fallback in `montage/songpick/`:
  - Spotify history parser (extended and account-data formats; podcasts, IPs and other export fields dropped);
  - album period from capture dates (trimmed, padded, widened when there are few plays, whole-history fallback);
  - period affinity with a "more than usual for you" lift, plus a reason per song;
  - `shortlist()` and `python -m montage.songpick` (CLI);
  - synthetic history generator `scripts/fixtures_history.py`;
  - hygiene rule plus `.gitignore` entries for listening-history files.
- Tests: `tests/test_songpick.py` passes locally (16 tests, plus 2 hygiene). No GPU, media or network needed.
- Next: team review of the roadmap and of this branch. Then 12.5 (tag/CLIP vibe match), 12.6 (app tab), 12.7 (local library matching); a full `pytest -q` run on Colab before merging.
- Blockers: Track 1 ownership not agreed yet; `montage_data` not yet shared with Andrew.
- Heads-up: on the branch only. New schemas `ListeningEvent`, `TrackCandidate`, `SongPick` (types.py and schemas.md; no existing model changed). New config section `songpick` (`SongpickCfg`, required in `Config`).
- Heads-up: `tests/test_jobs.py::test_job_stop` fails on macOS (pre-existing, also on main; jobs.py is untouched). It passes on Colab/Linux.

## 2026-11-04 ET | Andrew | planning (song-pick long-term ranking) | branch main
- Done: ROADMAP F1 revised. The phase 12 play-count affinity is marked temporary. Long term, the song pick ranks by **song-sentiment match** (photo valence/arousal + CLIP vs song valence/arousal from tags, then from the MERT head once audio exists) among songs from an **age-scaled time window**. The window is centered on the album's median date: about a month for photos from a year ago, a season for photos from five years ago, up to about half a year for older ones (config table `songpick.window_by_age_days`, tuned in the human study). Affinity stays as eligibility and tie-break. Schedule: window in week 2, sentiment ranking in week 6.
- Next: team review of ROADMAP.md.
- Blockers: none.

## 2026-11-05 04:35 ET | Keshav | phase 13 (Beat This! mirror) | branch phase-13-beat-this-mirror (pushed, no PR yet)
- Done: found why Beat This! never ran after 2026-10-27. Its checkpoint host returned HTTP 500 and no copy was ever saved on Drive, so every run used librosa beats. Song analyses cached during the outage also kept librosa beats for good, because the cache was redone when the emotion source changed but not the beat source. The host works again, and the checkpoint is now cached on Drive (`weights/beat_this-final0.ckpt`, sha256 checked).
- Done (code): `ensure_checkpoint()` takes the Drive copy, then the torch hub cache, then each `music.beat_this.sources` entry in order; every copy must match the sha256 in config. A failed load retries after `retry_s` (it used to fail for the life of the process). Song analyses cached with librosa beats are redone once Beat This! loads. Smoke checks `beat_this` (shows which source was used) and `beat_this_sources` (probes each URL). New `scripts/mirror_beat_this.py --check | --cache | --upload <hf repo>`. `test_app` ignores the app password saved in montage_env.sh and always stops its server.
- Tests (Colab L4): full `pytest -q` 131 passed, 8 skipped (API key, timing), 3 errors in test_app (the saved app password turned on login; fixed, then test_app 4 passed). Music + mirror tests 26 passed with the cache fix. Smoke: beat_this PASS (99% within 30 ms on click_120), beat_this_sources PASS. Local: 78 passed.
- Next: publish the Hugging Face mirror (needs an HF account and a write token): `python scripts/mirror_beat_this.py --upload <user>/beat-this-mirror`, then put the printed pinned URL first in `music.beat_this.sources`. Open the PR when Keshav says so.
- Blockers: HF write token for the mirror upload.
- Heads-up: new config section `music.beat_this` (checkpoint, sha256, sources, retry_s; required in `MusicCfg`). Songs cached with librosa beats are re-analyzed once, on the first run where Beat This! loads. No schema changes.
## 2026-11-05 03:35 ET | Keshav | phase 13 (render cache) | branch phase-13-render-cache
- Done: per-shot render cache (Track 4, ROADMAP item 7), spec `docs/spec/13_render_cache.md`. New `montage/render/shot_cache.py`. `render_edl` now reuses encoded shots whose key (source hash, in-point, length, framing, Ken Burns, face, size, CRF, render config) is unchanged, encodes a shot used twice only once, and caches the AAC song excerpt (keyed on the hash of the song file actually rendered, not the EDL's song_hash). Files are written atomically and LRU-pruned. Turning `render.shot_cache.enabled` off gives the old behavior.
- Tests: `tests/test_render_cache.py` passes locally (12 tests, media included). Full `pytest -q` locally: 96 passed, 11 failed; the same 11 fail on a clean copy of main on this laptop (librosa and scenedetect not installed locally, HDR fixture not flagged HDR). Colab A100 (commit 6f2d44f): full `pytest -q` 140 passed, 8 skipped (7 need ANTHROPIC_API_KEY, 1 timing test that runs only with MONTAGE_TIMING=1), 0 failed.
- Results (fixtures, 40-shot cut, recut changing 3 shots): Colab A100 11.9 s cold, 1.5 s recut; laptop 8.0 s cold, 1.7 s recut. Full cache hit: shots 0.02 s.
- Next: PR review by a teammate; a recut timing on a real album (needs Drive) for RESULTS.md.
- Blockers: none.
- Heads-up: new config key `render.shot_cache` (`ShotCacheCfg`, required in `RenderCfg`). No schema changes.
- Heads-up: Colab ships an unrelated top-level `tests` package (in dist-packages) that shadows the repo's `tests/` folder. Import test helpers by module name (`from conftest import ...`, `from test_render import ...`), never `from tests.<module> import ...`.
## 2026-11-05 ET | Andrew | phase 12 | branch phase-12-songpick (pushed, not merged)
- Done: song pick v2 on the branch.
  - **Connect Spotify** (`montage/songpick/spotify.py`): OAuth with PKCE, no client secret, scopes recently-played + top tracks only. The redirect goes through `docs/spotify/callback.html` (GitHub Pages), which only returns to *.gradio.live or localhost. Token and listening data stay in the browser session.
  - **Multi-source suggestions** (`pick.suggest`): recent plays inside the album period + the top-tracks lists that overlap it (narrower lists weigh more) + the optional data export. Photos older than a year get the 1-year list and a note to upload the export.
  - **Opt-in YouTube audio** (`montage/songpick/youtube.py`, yt-dlp): picks the official "<Artist> - Topic" upload, penalizes live/cover/remix, checks the length against Spotify. Audio is cached on the private Drive.
  - **App panel** "Pick a song for me (Spotify)" fills the Song box; Generate is unchanged.
  - Spec 12 and README updated; ROADMAP F1, CLAUDE.md §11 and PLAN decisions updated on main.
- Tests: `tests/test_songpick.py` + `tests/test_songpick_connect.py`: 53 pass locally, plus 1 live YouTube test (`@pytest.mark.network`) that runs on Colab. The app builds with gradio 6.30.0. It has not been run end to end yet: that needs the Spotify app and Colab.
- Next (Andrew, human steps):
  1. Create the Spotify app (Premium account), add the redirect `https://andrewl1698.github.io/bac_prototype/spotify/callback.html`, and allowlist up to 5 users.
  2. Enable GitHub Pages (branch `phase-12-songpick` /docs until merge).
  3. Add the Colab Secret `SPOTIFY_CLIENT_ID`.
  4. Start the app from the branch (`%run scripts/start_app.py --branch phase-12-songpick`) and try connect -> suggest -> use -> Generate.
  5. Full `pytest -q` on Colab before merging.
- Blockers: Track 1 ownership not agreed yet. YouTube may block downloads from Colab IPs ("confirm you're not a bot"); upload is the fallback.
- Heads-up (branch only): schemas `ListeningEvent` (+source, duration_ms), new `TopTrack`, `TrackCandidate` (+duration_ms, sources), `SongPick` (+sources). New config `songpick.w_sources`, `songpick.spotify.*`, `songpick.youtube.*`. New requirements `yt-dlp[default]>=2025.10.22`, `requests>=2.31`. New pytest marker `network`. The bootstrap passes the optional Colab Secret `SPOTIFY_CLIENT_ID`.

## 2026-11-08 02:47 ET | Keshav | app UI redesign + exclude fix | branch claude/montage-ui-design-critique-1fa16d (PR #2)
- Done: design critique of the Gradio app, then three commits. (1) Layout: preview is output-only, Generate under the brief, Upload/Demo toggles so a demo album can't silently override uploads, Recut/Export disabled until a cut exists. (2) Restyle: new `montage/app/theme.py` (warm graphite + soft apricot, dark in every OS mode, Geist / Geist Mono); editor workspace with Media / program monitor / Director panels, a timeline strip with mono timecodes and pinned/out marks, a readout strip (tempo, shots, length, director), a shot inspector that keeps the "why" after pinning, and Under the hood / Compare / Rate moved into a collapsed Lab drawer. Progress shows on the monitor only. `PRODUCT.md`, `DESIGN.md` and `.impeccable/` record the design. (3) Fix: excluding a shot now also drops overlapping windows of the same video and near-duplicate photos (`pipeline.expand_excluded`), so excluded footage no longer comes back on Recut.
- Tests: local `pytest -q -m "not gpu and not media and not api"`: 82 passed, 1 skipped (incl. new `test_expand_excluded_covers_same_footage`). App run on Colab A100 from the branch code on the "Summer Trip (picked)" demo album. Full GPU/media suite (`tests/test_app.py` etc.) not yet run on these commits.
- Next: teammate review of PR #2; full `pytest -q` on Colab before merging.
- Blockers: none.
- Heads-up: `/generate` and `/recut` keep their first 11 outputs (new outputs appended). `montage/app/gradio_app.py` is largely rewritten: Andrew's `phase-12-songpick` branch adds a panel there, so expect a merge conflict; the song-pick panel would fit in the Media panel. No schema or config changes.
## 2026-11-07 ET | Andrew | planning (2-week re-scope) | branch main
- Done: re-scoped the extension to 4 people x 2 weeks and reframed the product as an **automatic montage maker** (one click; brief and notes optional; no timeline editor; a simple "My montages" gallery). ROADMAP.md rewritten; PLAN.md goal, tracks, phases, cut order and decisions updated; CLAUDE.md §1 and README intro updated.
  - Song pick has three modes: Connect Spotify (songs played in the past year, released near the photos' median date), best vibe fit, full export upload.
  - ML priority: 1. song-vibe matching, 2. CUFED photo importance, 3. contrastive song model (go/no-go on day 3), 4. story/event ordering. Cut order is the reverse.
- Next: agree track owners; update `docs/spec/12_songpick.md` on `phase-12-songpick` for the release-date and best-vibe modes; Track 3 checks contrastive dataset access by day 3.
- Blockers: track owners not agreed.
- Heads-up: scope change. Phases 14 (temporal emotion), 16 (people-aware), 19 (learned preferences), 20 (9:16/variable length), 21 (FastAPI + timeline editor) are dropped. New phases 22 (contrastive model) and 23 (gallery). No code, schema or config changes.

## 2026-11-08 01:45 ET | Keshav | phase 17 (story order) | branch phase-17-story-order (PR)
- Done: story order is the default. Rules director: chronological unless the brief asks for another order (shuffle, mix it up, random order, ...). Claude prompt says the same, and adds segments only when the brief names a part of the song. New planner term `planner.w_timeline` 4.0 (slot j draws from the same fraction of the album by capture-time rank): the old pairwise term alone left cuts out of order. Event coverage term dropped (not needed, see PLAN Decisions). Specs 05 and 06, PLAN, README, RESULTS updated.
- Tests: local 82 passed, 1 skipped (no GPU/media/API marks). Colab A100 full `pytest -q` with the API key: 148 passed, 1 skipped (timing opt-in), 1 failed: `test_9a.py::test_note_faster_adds_shots` (18 -> 18 shots after "faster"). It fails the same way on main; it was skipped in earlier runs that had no API key. Not fixed here.
- Results: story order (Kendall tau vs capture time) -0.07 on main today -> 0.66-0.72 (Claude plans) / 0.90 (rules plans); mood coupling 0.49 -> about 0.39. Recut timing on the real demo album (phase 13 follow-up): cold render 22.7 s, recut with one shot excluded 11.2 s (21 of 47 shots reused). Both in RESULTS.md.
- Next: teammate review of the PR. Fix or rewrite test_note_faster_adds_shots (pre-existing). Open the PR for `phase-13-beat-this-mirror` (pushed 2026-11-05, no PR): main still uses librosa beats for songs cached during the Beat This! outage (the demo album run reported `beats:librosa`), and that branch fixes it.
- Blockers: none.
- Heads-up: new config key `planner.w_timeline` (required in `PlannerCfg`). Default plans are now chronological; the unpushed branch `claude/alternative-ai-models-6ab256` has a `director_compare` check ("defaults" case) expecting not chronological: flip it before merging. No schema changes.

## 2026-11-08 18:20 ET | Andrew | phase 12 | branch phase-12-songpick (PR)
- Done: fixes from the first Colab test, and the three song-pick modes from the Nov 7 roadmap.
  - **Modes** (`pick.suggest(mode=...)`, app radio **How to pick**): "Songs from back then" (default: past-year songs whose album release date is in an age-scaled window around the photos' median date, or that were played during the album; remaster/compilation dates skipped), "Best vibe fit" (dates ignored; a placeholder ranked by listening until the vibe match lands), "My full Spotify history" (the export inside an age-scaled listening window). Before this, every pick was the top 5 of the year, because the 1-year list overlapped any photo date.
  - **YouTube on Colab:** optional Colab Secret `YOUTUBE_COOKIES` (spare account; raw or base64), `deno` for yt-dlp's challenges, clearer errors, and a YouTube search link + upload when the fetch is off or blocked.
  - **start_app.py** now switches to `--branch` before loading the bootstrap, so a fresh runtime no longer runs main's bootstrap (which ignored `SPOTIFY_CLIENT_ID`).
  - Rebased onto main (render cache, Nov 7 re-scope); spec 12, schemas, README, CLAUDE §11 and PLAN decisions updated.
- Tests: `tests/test_songpick*.py` (new `test_songpick_modes.py`) + hygiene: 74 pass locally, 1 network test skipped. The app builds with gradio 6.30.0. `test_jobs.py::test_job_stop` still fails on macOS only (unrelated).
- Next: Andrew tests on Colab (add `YOUTUBE_COOKIES`; until this merges, run `!cd /content/bac_prototype && git fetch -q && git checkout -q phase-12-songpick && git pull -q` before the start cell on a fresh runtime); full `pytest -q` on Colab; review and merge the PR. Then 12.8, the stage A vibe match.
- Blockers: Track 1 owner still to confirm. YouTube may still block even with cookies (cloud IPs); upload stays the fallback.
- Heads-up (branch, lands with the PR): schemas `ListeningEvent`, `TopTrack`, `TrackCandidate` gain `release_date`, `release_precision`, `release_reliable`; `SongPick` gains `mode`, `period_source` gains `release`/`release_widened`. Config: new `songpick.default_mode`, `window_by_age_days`, `max_window_days`, `release.*`, `youtube.cookies_env`; `songpick.max_pad_days` removed. Requirements: `yt-dlp[default]>=2026.10.26`, new `deno==2.9.8`. New optional Colab Secret `YOUTUBE_COOKIES`. Hygiene blocks `*cookies*.txt`.

## 2026-11-09 19:13 ET | Andrew | phase 12 | branch phase-12-songpick (PR #5)
- Done: review fixes from Keshav on PR #5.
  - Fetched YouTube songs are no longer served: `cache/youtube_audio` moved from Gradio's `allowed_paths` to `blocked_paths` (`gradio_app.served_paths`); "Use this song" plays a temp copy (`youtube.serve_copy`).
  - After Connect Spotify the page drops `?spotify_code=&state=` from the address bar, so a refresh no longer shows "link expired".
  - Windows-safe tests (path compare via `Path`, no chmod check on win32); one score blend (`pick._blend`) for `_rank` and `_release_pick`; `return_hosts` comment plus a test that `callback.html` lists the same hosts; removed the unused `period.album_period` and `spotify.state_app_url`.
- Tests: `tests/test_songpick*.py` + hygiene: 75 pass locally, 1 network test skipped; the app builds with gradio 6.30.0.
- Next: full `pytest -q` on Colab; merge. If #3 or #4 lands first, rebase and keep every PLAN.md row and decision from both sides.
- Blockers: none.
- Heads-up: the YouTube audio cache is never an allowed Gradio path (CLAUDE.md §11).

## 2026-11-10 ET | Andrew | phase 12.8 | branch phase-12-vibe
- Done: stage A song-vibe match (Track 1, ML #1), spec 12 section 6b.
  - `montage/songpick/vibe.py`: album side from the editor's cached ingest + features (pooled CLIP embedding per asset; absolute mood from the raw CLIP mood poles), song side from tags (CLIP text prompt ensemble + a hand-set tag valence/arousal lexicon `configs/tag_mood.tsv`). vibe = mean of the CLIP match and the mood match; untagged songs get the median.
  - `montage/songpick/tags.py`: Last.fm track/artist tags (new optional Colab Secret `LASTFM_API_KEY`), MusicBrainz artist tags for the gaps (no key, 1 request/s, capped). Names only leave the machine; tags are cached in memory only.
  - `pick.suggest(vibe_scorer=...)`: the vibe orders all three modes (`alpha_by_mode`); release eligibility unchanged. The app's Suggest songs computes the photos' mood (so Generate is warm afterwards) and shows the tags in each reason.
- Tests: `tests/test_songpick_vibe.py` (19 local + 1 gpu + 1 network) and the existing song-pick tests: 102 pass locally, 2 skipped; the live MusicBrainz lookup passes from the laptop.
- Next: Colab (Andrew): add the `LASTFM_API_KEY` secret, start the app from `phase-12-vibe`, calibrate `songpick.vibe.album_mood_scale` on the demo + eval albums (currently a guess, 2.0), run the gpu/network tests and full `pytest -q`, try a party vs a calm album in all three modes; RESULTS.md table; PR. Then 12.9 (MERT sentiment on fetched audio).
- Blockers: none.
- Heads-up: schemas: `TrackCandidate` gains `vibe_clip`, `vibe_mood`, `valence`, `arousal`, `tags`; `SongPick` gains `album_valence`, `album_arousal` (all optional). Config: new `songpick.vibe.*`; `songpick.alpha` removed (now `songpick.vibe.alpha_by_mode`). New file `configs/tag_mood.tsv`. Bootstrap passes the optional Colab Secret `LASTFM_API_KEY`.

## 2026-11-11 ET | Andrew | phase 12.8 | branch phase-12-vibe
- Done: calibrated the album mood on Colab (demo Summer Trip + eval sedona_1/2). Raw arousal is negative on all three, so the album mood now subtracts a center before the scale: new config key `songpick.vibe.album_mood_center {valence 0.28, arousal -1.53}`, `album_mood_scale {valence 1.0, arousal 0.6}`. Summer Trip reads energetic, sedona_1 warm and calm, sedona_2 melancholic.
- Tested on Colab (A100): song-pick + hygiene tests 96 passed, 1 skipped (incl. the live Last.fm/MusicBrainz lookup). In the app, Summer Trip and sedona_1 get different suggestions.
- Next: PR for 12.8 stage A (merged main into the branch; full `pytest -q` on Colab before merging). Then tune the vibe scoring and 12.9 (MERT valence/arousal on the fetched audio).
- Blockers: none.
- Heads-up: new config key `songpick.vibe.album_mood_center`.
- Results: calibration table in RESULTS.md (phase 12.8 section).
## 2026-11-10 01:49 ET | Keshav | app UI: Print Table look + Revise panel | branch claude/montage-ui-design-critique-1fa16d (PR #2)
- Done: (1) Revise loop in one panel, in task order: print strip, Selected shot (with why), Note for the editor, Changes with Recut first. Pin/Exclude became Keep/Stop keeping and Remove/Put back; pending changes listed live with "Recut · N changes"; the note clears after a recut; "Put back removed shots" undoes removals after a recut. (2) Print Table look, picked in an Impeccable direction round: neutral black, white text, one signal red; Archivo with tabular figures; timeline shots are white instant prints with a state cell in the bottom margin. Themed error/empty states; Gradio footer hidden. (3) Merged main (phase 12) into the PR: the "Pick a song for me (Spotify)" accordion now sits in the Media panel; "Use this song" switches the song source to Upload so the picked song shows. (4) Planner error now ends "Put back at least one shot, then recut."
- Tests: Colab A100 full `pytest -q` on the merged commit ee03dd5: 215 passed, 8 skipped (7 need ANTHROPIC_API_KEY, 1 timing test needs MONTAGE_TIMING=1), 0 failed. Local non-GPU suite: 154 passed, 2 skipped. Playwright replay of the Revise loop on a stub pipeline passes at 1440x900 and 390 wide.
- Next: teammate review of PR #2.
- Blockers: none.
- Heads-up: montage/app/gradio_app.py layout changed again (Revise panel, Spotify accordion moved into the Media panel); /generate and /recut keep their first 11 outputs (new outputs appended). The app's look lives in montage/app/theme.py; DESIGN.md and .impeccable/design.json describe it. No schema or config changes.
## 2026-11-11 ET | Andy | CLAUDE.md rules | branch docs-claude-md-rules (PR)
- Done: two new team rules in CLAUDE.md. (1) Coding: readable first, then as concise as possible, in one consistent style (section 8). (2) Never push to `main`: every change reaches `main` through a pull request (new golden rule 9; "Finishing a phase" now ends with opening a PR; later golden rules renumbered, no-AI-attribution is now 12).
- Next: team review of the PR.
- Blockers: none.
- Heads-up: workflow change for everyone: open a PR instead of fast-forwarding `main`.
## 2026-11-04 ET | Andy | phase 14 | branch phase-14-temporal-emotion (local, not pushed)
- Done: claimed phase 14 (temporal emotion, Track 2), provisional until track owners are agreed. Wrote `docs/spec/14_temporal_emotion.md`. On the branch:
  - `montage.music.emotion.make_temporal_head`: BiGRU over the song's MERT window sequence (shared by training and inference);
  - inference fallback chain: temporal head -> 9B window head -> heuristic (`predict_emotion_detail`; `predict_emotion` unchanged);
  - `training/emotion/temporal.py`: training on the 9B DEAM shards and split, window-head baselines retrained on the same seeds, per-song CCC report, deploy gate;
  - cached song analyses now keyed on the emotion model id + weights hash.
- Tests: `tests/test_temporal_emotion.py` (7 tests, CPU only, synthetic data) pass locally, plus the existing suite (except the known macOS `test_job_stop`).
- Next: run `python scripts/run_job.py --name emo_temporal -- python -m training.emotion.temporal` on Colab (needs the DEAM MERT shards on Drive), copy the table to RESULTS.md; then 14.2 PMEmo.
- Blockers: `montage_data` access for Andy (shards, weights).
- Heads-up: new config keys `music.emotion.use_temporal`, `music.emotion.temporal_weights`, `music.emotion.temporal.*` (with defaults). New internal field `FullAnalysis.emotion_model`: existing cached song analyses are recomputed once. No `types.py` / `schemas.md` change.
- Heads-up: EmoMusic is a subset of DEAM, so it is dropped from the ROADMAP item 1 data plan (see PLAN Decisions).

## 2026-11-10 ET | Andy | phase 14 | branch phase-14-temporal-emotion (pushed, not merged)
- Done: rebased the phase 14 branch onto main (after the 2-week re-scope and PR #5). PLAN.md conflict resolved: main's re-scoped phase list kept, with a note that Andy continues 14 on this branch; Current work and Decisions keep both sides. Added `docs/MUSIC_EMOTION.md` (track overview and Colab run book). Branch pushed so Colab can pull it.
- Tests: local `pytest -q` 150 passed, 78 skipped (torch/GPU/media tests skip on the laptop; `test_job_stop` deselected, known macOS issue).
- Next: 14.1 on Colab: bootstrap with `--branch phase-14-temporal-emotion`, run `tests/test_temporal_emotion.py`, then the `emo_temporal` training job (MUSIC_EMOTION.md section 5).
- Blockers: `montage_data` access for Andy (DEAM MERT shards); phase 14 is outside the 2-week re-scope until the team agrees.

## 2026-11-11 ET | Andy | phase 14 | branch phase-14-temporal-emotion (pushed, not merged)
- Done: 14.1. Colab set up for Andy (T4, montage_data shortcut). `tests/test_temporal_emotion.py` 7 passed on the GPU runtime. `emo_temporal` job trained on the 9B DEAM shards (8 min, most of it loading shards from Drive) and passed the deploy gate: `weights/emotion_temporal.pt` written (9B `emotion_head.pt` untouched). Bootstrap fix: no crash on a runtime without `nvidia-smi`.
- Next: 14.3 annotator-lag study; 14.2 PMEmo; 14.4 eval grid with the temporal head; then the phase 14 PR.
- Blockers: none. Phase 14 is still outside the 2-week re-scope until the team agrees.
- Heads-up: `weights/emotion_temporal.pt` is on the shared Drive, but only code on this branch loads it; main is unaffected until merge (then each cached song analysis is recomputed once).
- Results: test arousal CCC per song 0.096 -> 0.177, valence 0.046 -> 0.116; pooled arousal CCC 0.822 -> 0.838. Full songs: within-song arousal 0.154 -> 0.129 (slightly worse), valence and pooled better. See RESULTS.md.

## 2026-11-11 ET | Andy | phase 14 | branch phase-14-temporal-emotion (pushed, not merged)
- Done: 14.3 annotator-lag study (`training/emotion/lag.py`, job `emo_lag`, 15 min on a T4; test for the target shift added; phase 14 tests 8 passed on Colab). Nothing deployed.
- Next: decide whether to retrain the deployed temporal head at about a 2 s lag so its curves line up with the music; then 14.2 PMEmo and 14.4 eval grid.
- Blockers: none.
- Results: best window head (3 s lag) arousal CCC per song 0.129 vs temporal head 0.177 at 0 s; about 40% of the arousal gain is lag, none of the valence gain (window head 0.03-0.05 at every lag, temporal 0.10-0.13). The temporal head is best at 0 s and declines with lag, so it already absorbs the delay. See RESULTS.md.

## 2026-11-11 ET | Andy | phase 14 | branch phase-14-temporal-emotion (pushed, not merged)
- Done: `--lag` option for `training.emotion.temporal`; retrained and deployed the temporal head at a 2 s lag (job `emo_temporal_lag2`). The no-lag report and checkpoint are backed up in `eval/emotion_temporal_lag0/`. `docs/MUSIC_EMOTION.md` section 0 now records this session in plain language.
- Next: 14.4 eval grid with the deployed head; 14.2 PMEmo; then the phase 14 PR (after the team agrees on the re-scope).
- Blockers: none.
- Heads-up: `weights/emotion_temporal.pt` was replaced (2 s lag). Only code on this branch loads it.
- Results: test arousal CCC per song 0.168, valence 0.115 (against 2 s-shifted targets); curves lead the annotations by 2.0 s (no-lag head: 0.5 s). See RESULTS.md.

## 2026-11-11 ET | Andy | phase 14 | branch phase-14-temporal-emotion (pushed, not merged)
- Done: 14.4 edit comparison (`training/emotion/edit_compare.py`, job `emo_edit`, 8 min): full editor on the phase 11 eval set with the 9B head vs the deployed temporal head, same plans and code; output in `eval/emotion_edit/` (phase 11 grid files untouched). Diagnosed why the temporal curves look flat in the excerpt (smoother within 30 s, not a song-length problem).
- Next: human side-by-side of a few renders (window vs temporal); then 14.2 PMEmo; phase 14 PR after the team agrees on the re-scope.
- Blockers: none.
- Results: beat hit and section cuts 100% for both; 94% of screen time shows different shots; mood coupling +0.39 -> +0.50, pace coupling +0.65 -> +0.53, brief adherence +0.81 -> +1.03 (couplings measured against each run's own curves). Arousal std in the excerpt 0.046 -> 0.017. No measurable gain in the edits yet; see RESULTS.md.

## 2026-11-11 ET | Andy | phase 14 | branch phase-14-temporal-emotion (pushed, not merged)
- Done: 14.2 PMEmo. `training/emotion/download_pmemo.py` (Hugging Face mirror csdhbg/PMEmo2019, checked against the official layout; 735 songs kept), `extract_mert --dataset pmemo` (9 min on a T4, shards in `datasets/pmemo_mert/`), `temporal.py --train-on deam pmemo --tag <name>` (reports DEAM test, DEAM full and PMEmo test separately). Trained DEAM-only and DEAM + PMEmo at a 2 s lag, not deployed.
- Next: decide whether to deploy the DEAM + PMEmo head; human side-by-side of window vs temporal montages; phase 14 PR after the team agrees on the re-scope.
- Blockers: none.
- Heads-up: new datasets on the shared Drive: `datasets/pmemo/` (audio + annotations) and `datasets/pmemo_mert/`. `extract_mert.shard_dir()` now takes a dataset name (default "deam", so existing callers are unchanged).
- Results: PMEmo test pooled arousal CCC 0.51 (DEAM-only) -> 0.80 (DEAM + PMEmo), valence 0.38 -> 0.69; within-song CCC and DEAM test unchanged within the seed spread. See RESULTS.md.

## 2026-11-11 ET | Andy | phase 14 | branch phase-14-temporal-emotion-pr (PR open)
- Done: rebased onto main (PR #7 merged, so its commits dropped out) on a fresh branch; `music.emotion.use_temporal` now defaults to false; a failed temporal-head load is remembered so cached analyses stay valid; PLAN (current work, 5 decisions), README (phase 14, commands), guide updated; PR opened.
- Next: run `tests/test_temporal_emotion.py` and `tests/test_music.py` on Colab against this branch (torch tests skip locally); human side-by-side of montages, then decide whether to switch the temporal head on; decide whether to deploy the DEAM + PMEmo head.
- Blockers: none. Phase 14 is still outside the 2-week re-scope until the team agrees.
- Heads-up: merging adds config keys `music.emotion.use_temporal` (default false), `temporal_weights`, `temporal.*`, and the cached-analysis field `emotion_model`: each song's cached analysis is recomputed once after merge (MERT runs again for that song). New datasets on the Drive: `datasets/pmemo/`, `datasets/pmemo_mert/`.

## 2026-11-15 17:30 ET | Keshav | app speed + no Ken Burns | branch app-speedups
- Done: (1) the app starts loading CLIP in a background thread at launch (first generate after an app start no longer pays 10-20 s to load it); (2) `_build_state` starts `ensure_proxies` for the album's HDR videos in a background thread (only demo prep did this); (3) Ken Burns removed: the planner sets `kenburns=None` and no longer picks the panorama `pan` framing (wide panoramas get `fill_blur`); a still photo renders one frame and repeats it. Profiling on Summer Trip (A100, 21-shot cut, warm app): render 19-22 s (14 video shots ~14 s, 7 photos ~3 s), director 6 s, plan 0.5 s (11-20 s on the first generate per process). No gain measured from GPU decode, fewer x264 threads, a quarter-size blur, or local copies of Drive sources; 540p previews save 17%.
- Tests: local `pytest -q` 157 passed, 68 skipped; new still-frame check in `test_kenburns_smooth`.
- Next: time a warm generate and a first generate after app start on Colab with this branch.
- Blockers: none.
- Heads-up: config keys removed: `render.pano_aspect`, `render.kb_base`, `render.kb_gain`, `render.kb_max_pan`. CLAUDE.md section 1 now says photos are still frames. No schema changes (`Shot.kenburns` stays, now always None from the planner).
## 2026-11-15 15:45 ET | Keshav | director: hard "no people" filter | branch director-avoid-people (PR)
- Done: "no people" briefs now work. Diagnosis on the Summer Trip demo album (183 candidates, 54% with faces): a "make sure it has no people" brief kept 12 of 34 shots with faces (14 with no brief). Claude wrote good avoid queries in earlier sessions ("group of friends", "couple", "person", "child", "selfie"), so the gap was the planner, not the model: the soft z-scored avoid penalty barely separates people shots (CLIP cos 0.153 vs 0.143 for "people"). Now an avoid query naming people (`director.people_filter.words`) hard-excludes candidates with a detected face or CLIP "a photo of people" vs "a photo" > 0.5 (AUC 0.93 against the face detector). Pins and must-include stay; skipped with a note if nothing would be left. Result: 0 shots with people, same 51.5 s length (19 longer shots).
- Tests: new `test_people_avoid_is_a_hard_filter`; local `pytest -q` 158 passed, 68 skipped.
- Next: look at the fixed cut's storyboard for people seen from behind (faces and CLIP both miss some). Then the Ollama director (branch `claude/alternative-ai-models-6ab256`, rebase on main).
- Blockers: none.
- Heads-up: new config key `director.people_filter` (`words`, `prompts`, `min_prob`; required in `DirectorCfg`). The shared song cache on Drive was written by a branch with a `FullAnalysis.emotion_model` field, and main cannot read it (`TypeError` in `music.profile.load_cached`); every demo song fails on main until that branch merges or main ignores unknown keys.
## 2026-11-10 11:48 ET | Shiven | phase 15 | branch phase-15-cufed (local; to push and open a PR)
- Done: claimed phase 15 (Track 2, photo-album importance) and did days 1-3 of the ROADMAP schedule.
  - Spec `docs/spec/15_cufed.md` (spec 10's optional 10B section now points to it): dataset facts, three download sources, label mapping, features, the days 4-7 eval and deploy rule, acceptance tests.
  - `training/importance/cufed.py`: finds or downloads CUFED / ML-CUFED (manual copy under `datasets/importance/cufed/raw/` -> the authors' archive via `importance.cufed.official_url` -> the Hugging Face mirror), safe zip/tar extraction, layout check, opt-in Flickr fill for missing photos, and the label mapping `cufed/mapping.json` (one group per album; y = min-max within the album's photos on disk; drops with reasons).
  - `training/importance/cufed_features.py`: every album through `build_media` + `extract` unchanged, one album per call; per-album npz files (resumable) and `datasets/importance/cufed_photos.npz` (X, y, heuristic, aesthetic, group, dataset, event, photo; same core keys as `windows.npz`).
  - Dataset findings (2026-11-10): the authors' page cannot be reached from the cloud workspace; the HF mirror `Shawn-Huang/CUFED-AlbumBench` has images for the 133-album test split only (byu-vision/albumbench#2); the "CUFED"/"CUFED5" Google Drive sets from super-resolution papers have no importance labels and are rejected by the layout check.
- Tests: `tests/test_cufed.py` 13 pass locally (+ `test_cufed_parity`, gpu/media, for Colab). Full `pytest -q -m "not gpu and not api and not network"` locally: 194 passed, 6 skipped, 1 failed (`test_music::test_sections`, which also fails on a clean main on this machine: no torch, so Beat This! falls back to librosa). The real ingest/candidates/extract path was also run on a synthetic CUFED album with the neural models stubbed: rows, labels, events, and an exact-duplicate photo dropped by ingest all came out as specified.
- Next: on Colab, `python -m training.importance.cufed --inspect`, then the `cufed_dl` job (first try the official link: copy it from the authors' page into `--set importance.cufed.official_url=...`), then `cufed_features --limit 5` as a smoke run, then the full `cufed_feats` job and `pytest -q` (incl. `test_cufed_parity`). Days 4-7: generalize `evaluate.py` to a CUFED column, train, compare with the deployed ranker, deploy decision.
- Blockers: none in code. Needs the shared `montage_data` Drive and Colab access for Shiven; the full 1,883-album dataset needs the official link (the mirror is the 133-album test split).
- Heads-up: new config section `importance.cufed` (`CufedCfg`, required in `ImportanceCfg`). No schema changes. New data under `montage_data/datasets/importance/cufed/` and `cufed_photos.npz` (Drive only).

## 2026-11-10 12:25 ET | Shiven | phase 15 | branch phase-15-cufed (local)
- Done: checked the official CUFED download by hand. The authors' site times out from a normal browser too. Its last Wayback Machine capture (2024-04-20) leads, through the Yahoo YFCC100M terms page, to a Google Drive file that now says "file does not exist"; the Wayback Machine has no copy. Spec 15, config comments and a PLAN decision updated: the Hugging Face mirror (133 albums) is the main source, plus the opt-in Flickr fill. CUFED data follows the YFCC100M terms (no redistribution, no identifying people, attribution in published results).
- Next: Colab: `--inspect`, the `cufed_dl` job, check whether the mirror's labels cover more than the 133 albums with photos (then try the Flickr fill), then the feature job.
- Blockers: the full 1,883-album set is only available if the authors re-share it.

## 2026-11-13 20:45 ET | Shiven | phase 15 | branch phase-15-cufed
- Done: days 1-3 on real data (Colab T4). `cufed_dl`: Hugging Face mirror `Shawn-Huang/CUFED-AlbumBench`@d1e9a034, 133 albums, 5,665 labeled photos, all on disk; mapping: 133 kept, nothing dropped. `cufed_feats`: 133 albums, 5,657 photos with features (8 exact duplicate files inside albums dropped by ingest, as designed). `tests/test_cufed.py` on Colab: GPU parity passes.
- Done: review fixes for PR #6 (Keshav). Item 1, the log capture test: fixed earlier by letting `montage` logs propagate to pytest's `caplog` inside the test (`capsys` would miss them whenever an earlier test created the stdout handler, since the handler keeps the stdout it saw first). Item 2: no false super-resolution warning on reruns once the mirror is in `raw/hf/` (new test). Item 3: archive extraction treats names starting with `/` or `\` or a drive letter as absolute on every OS; the failure test matches album folders by path parts. Item 5: the Flickr fill is removed (code, config, tests, spec, PLAN), since the mirror's labels cover only albums whose photos are all present. Rebased on `main` (PLAN conflict: kept every row and decision from both sides).
- Tests: `tests/test_cufed.py` 13 passed, 1 skipped (gpu parity) locally.
- Next: on Colab, pull the branch and run the full `pytest -q` (incl. `test_cufed_parity`); `pytest -q tests/test_cufed.py` on Windows; post the counts and the pytest summary in PR #6.
- Blockers: none.
- Heads-up: `importance.cufed.flickr` is gone from the config (nothing else used it).

## 2026-11-13 21:00 ET | Shiven | phase 15 | branch phase-15-cufed-eval
- Done: days 4-7 code, on its own branch on top of PR #6. `training/importance/evaluate_cufed.py` (new; `evaluate.py` unchanged): CV by group with CUFED next to SumMe/TVSum (video folds identical to 10A), 5 training sets x {linear, mlp}, blends with the heuristic, comparison with the live ranker, deploy decision with a bootstrap CI, report + candidate checkpoint; `--deploy` is a separate step. Config `importance.cufed.eval`. `tests/test_cufed_eval.py` (6 tests, synthetic data, real trainer). `cufed_dl` now reports download progress to the job status.
- Next: on Colab, the `cufed_eval` job (about 30-40 min on the free T4 runtime's 2 CPU cores; resumable per configuration), then read `montage_data/eval/importance_cufed/report.md`; `--deploy` only if it says deploy; RESULTS.md CUFED column either way.
- Blockers: none.
- Heads-up: new config section `importance.cufed.eval`. No live weights change until someone runs `--deploy`.

## 2026-11-15 03:00 ET | Shiven | phase 15 | branch phase-15-cufed-eval
- Done: first `cufed_eval` run on Colab (T4): 14,832 rows; SumMe 24, TVSum 50, CUFED 133 groups. On held-out CUFED albums: live ranker as is 0.079, heuristic 0.166, learned on CUFED 0.305 (linear) / 0.304 (mlp), learned on all three 0.283 (linear). The run chose the live configuration (both/mlp) at alpha 0.25 (CUFED 0.167, "deploy"), but that drops TVSum from 0.407 to 0.082: not deployed.
- Done: photos get their own ranker (`importance_ranker_photo.pt`; `importance/blend.py` already ranks photos and videos separately). `evaluate_cufed` chooses it on CUFED alone and `--deploy` only writes the photo file; the SumMe guard is removed. Tests: blend (photos use the photo ranker, video scores unchanged, old formula without one) and the eval tests updated.
- Next: rerun `cufed_eval` on Colab (the CV is cached, so only the final retrain runs), read the report, then `--deploy` if it says so; RESULTS.md CUFED column.
- Blockers: none.
- Heads-up: new config key `importance.photo_ranker_weights`; `importance.cufed.eval.clearly_worse` is gone. Nothing changes for anyone until a photo ranker is deployed; the video ranker is never touched.

## 2026-11-15 03:15 ET | Shiven | phase 15 | branch phase-15-cufed-eval
- Done: `cufed_eval` rerun at bdb473e (CV from cache): photo ranker = learned on CUFED, linear, alpha 1: held-out CUFED tau 0.305 vs 0.079 for what photos used before (the video ranker as is), gain +0.226 (95% CI +0.189 to +0.262), 86% of albums better. Deployed with `--deploy` to `weights/importance_ranker_photo.pt`. RESULTS.md section "Importance ranker for photos (phase 15)", README.
- Next: PR review for days 4-7; days 8-10 (personalization) only if time.
- Blockers: none.
- Heads-up: a photo ranker is live (`montage_data/weights/importance_ranker_photo.pt`): every app now ranks photos with it once it runs this branch's `importance/blend.py` (main ignores the file until the PR merges). Videos are unchanged. To undo: delete that file.
## 2026-11-17 ET | Keshav Gollamudi | phase 13 | branch phase-13-beat-this-mirror
- Done: PR #4 review fixes. A song Beat This! rejects (fewer than 8 beats, or a run-time error) is cached with `beat_this_tried` and no longer re-analyzed on every call; Beat This! checkpoint downloads time out after `music.beat_this.timeout_s` (30 s, was 120 s per source, inside a user request); missing packages (`ImportError`) fail permanently instead of retrying every `retry_s`; `beat_this_sources` in `smoke_models.py` reuses `probe()` from `mirror_beat_this.py`; `fetch_verified` defines its copy/download helpers outside the loops; top-level imports cleaned up in `beats.py` and `demo_mode.py`; unused `LOADED_FROM` removed; merged main (README, PLAN rows from both sides kept).
- Next: run `tests/test_music.py` on Colab (the two cache tests need librosa), then merge.
- Blockers: none
- Heads-up: new config key `music.beat_this.timeout_s`; `FullAnalysis` gains `beat_this_tried` (old caches default to False, so librosa-cached songs are redone once when Beat This! loads, as before). PR #8 edits the same `analyze_song` reuse check: keep both conditions.

## 2026-11-17 15:30 ET | Shiven | phase 15 | branch phase-15-personalize
- Done: days 8-10, personalization from Keep/Remove (spec 15 section 6). `montage/importance/personalize.py` records each recut's pins and excludes as per-session embedding sums in `DATA_ROOT/prefs/<user>.json` and nudges importance toward shots like the kept ones and away from shots like the removed ones, within each modality; `pipeline.recut` records, `pipeline.plan_edit` applies (EDL note "personalized from N kept/removed shots"); failures only log a warning. `python -m montage.importance.personalize --show` / `--reset`. Offline check `training/importance/evaluate_personalize.py` (simulated user on CUFED, same event type vs unrelated control, beta_max sweep). Tests: `tests/test_personalize.py`, `tests/test_personalize_eval.py`, plus a GPU pipeline test for recut.
- Next: on Colab, the `personalize_eval` job, then set `importance.personalize.beta_max` (or `enabled: false`) from its recommendation; full `pytest -q` incl. the GPU pipeline test; PR after #10 merges.
- Blockers: none.
- Heads-up: `pipeline.plan_edit` has a new `personalize=True` argument (eval grids pass False); new config `importance.personalize` (+ `.eval`); new Drive folder `prefs/`. Until this branch merges nothing changes on main.

## 2026-11-17 15:00 ET | Shiven | phase 15 | branch phase-15-personalize
- Done: `personalize_eval` on Colab at a48ad43: recommended beta_max 0.3 (the default already): +0.023 tau for a user editing albums of the same event type (95% CI +0.017 to +0.031, 76% of albums better), -0.006 for an unrelated user (CI -0.013 to +0.000); 0.5 gains +0.038 but costs -0.023 for an unrelated user. RESULTS.md section "Personalization from Keep/Remove (phase 15)". Full `pytest -q` on Colab: 194 passed, 70 skipped.
- Next: PR (builds on #10).
- Blockers: none.
## 2026-11-18 01:07 ET | Andrew | phase 12.8 | branch phase-12-vibe
- Done: PR #9 review items. Keshav: full `pytest -q` on Colab (below); CLAUDE.md section 11 now lists the Last.fm and MusicBrainz tag lookups. Shiven: `vibe_clip` and `vibe_mood` are rank-normalized over the scored songs before mixing (S2, S3); the album mood is recalibrated on the 133 CUFED event albums + our albums with the new `scripts/calibrate_album_mood.py` (S1). Merged main twice (PLAN conflicts only; kept every row and decision from main).
- Done: app test on Colab T4. "Best vibe fit" gave Summer Trip and an upload of sedona_1 the same shortlist. Measured why: all three of our albums are photos from one trip (CLIP cos 0.98), while CUFED event albums get different songs (Birthday: party/danceable; Protest: aggressive/angry; Wedding: lovesong/mellow). Table in RESULTS.md. The calibration stays; centering the album CLIP embedding was measured and not adopted (PLAN decision).
- Done: **Connect Spotify** moved to the top of the Media panel, above the uploads: connecting reloads the page and dropped photos uploaded before it. End-to-end app flow re-tested by Andrew after the move: connect, upload, Suggest songs, uploads kept.
- Results: Colab T4, full `pytest -q -rs` on bd482e7 (the merge commit with main after #10, = what merges): 209 passed, 70 skipped, 0 failed. Earlier, on 1e75cd9 (rank normalization + calibration): 202 passed, 70 skipped, 0 failed. On 5929b4a (Connect Spotify move): `tests/test_app.py`, `test_songpick_connect.py`, `test_songpick_vibe.py`, `test_repo_hygiene.py`: 64 passed, 5 skipped (fixtures not generated). Local (no torch): song-pick + app + hygiene, 89 passed, 6 skipped.
- Next: after merge, 12.9 (sentiment match from the song's audio, MERT head) and 12.10 ("why this song"). Small follow-up: add "cpop", "c pop", "chinese", "mandopop" to `configs/tag_mood.tsv` (k-pop is there; songs tagged only with these are ranked by CLIP alone).
- Blockers: none.
- Heads-up: CLAUDE.md section 11 changed (Last.fm, MusicBrainz). Config `songpick.vibe.album_mood_center` / `album_mood_scale` have new values. `AlbumVibe` gains `raw` (the mood before center/scale). New script `scripts/calibrate_album_mood.py`. The Connect Spotify button moved out of the song-pick accordion.

## 2026-11-25 ET | Andrew | phase 24 | branch phase-24-simple-ui-docs
- Done: docs for a simpler, calmer everyday UI (no code): new `docs/spec/24_simple_ui.md`, ROADMAP section F6, PLAN phase 24 (24.0 / 24.1 / 24.2), a Current work row and a Decision. Stages: 24.0 Gradio cleanup (3-step flow at `/`, today's full app as the team lab at `/lab`, Print Table look kept but calmer, labels unchanged); 24.1 React (TypeScript) frontend on `@gradio/client` served from the same VM and share link, with popup Spotify sign-in; 24.2 FastAPI + React only on a trigger (spec 24 section 7).
- Next: Track 4 (Keshav) reviews the PR; then 24.0 on a new branch. In 24.1, CLAUDE.md's repo map and README gain `web/`.
- Blockers: none.
- Heads-up: phase 21 (FastAPI + timeline editor) is partly back as phase 24: a React frontend yes, FastAPI only on a trigger, timeline editor still out. 24.0 adds an `e2e` pytest marker (Playwright for Python). The generate/recut/export endpoint names and the first 11 outputs stay the contract the React app will use.
## 2026-11-18 ET | Andrew | phase 12.9 | branch phase-12-sentiment
- Done: 12.9 sentiment match from audio. With the YouTube box ticked (now above **Suggest songs**), Suggest fetches the best 6 songs of the tag ranking, reads each one's mood with the MERT emotion head over its default excerpt (the editor's cached `analyze_song`), and re-ranks them; the audio mood replaces the tag-lexicon mood for those songs ("Sounds upbeat, like your photos"). Unticked, blocked, or no MERT head: the tag ranking as before, with a note when the fetch failed. New `montage/songpick/sentiment.py`, `scripts/calibrate_song_mood.py`; `c-pop`/`cpop`/`mandopop`/`chinese` in `configs/tag_mood.tsv`.
- Results: local (no torch) song-pick + app + scaffold + hygiene: 119 passed, 7 skipped. Full local `pytest -q`: 210 passed, 82 skipped, 2 failed, both not from this branch (`test_job_stop` fails on main too on macOS; the live tag lookup flaked once, passes alone).
- Next: on Colab: confirm `weights/emotion_head.pt` loads (smoke `mert`), run `scripts/calibrate_song_mood.py` and put its center/scale in config (now 0/1 placeholders), gpu tests + full `pytest -q`, app test with the box ticked; seconds per song into RESULTS. Then 12.10 "why this song".
- Blockers: none (Colab not reachable from this session).
- Heads-up: schema: `TrackCandidate.vibe_sent`, `TrackCandidate.mood_source`, `SongPick.vibe_source` "audio" (all optional). New config `songpick.sentiment`. `pick.suggest` gains `sentiment_scorer`; `vibe._reason` is now `vibe.reason_line`. CLAUDE.md section 11 notes that the opt-in fetches several songs.

## 2026-11-18 ET | Andrew | phase 12.10 | branch phase-12-why (stacked on phase-12-sentiment)
- Done: 12.10 "why this song": one call to the director's model per Suggest writes a sentence per song from names, tags and mood words only (never listening data); the factual reasons move under "Details"; any failure shows them as before. New `montage/songpick/why.py`; `AlbumVibe.tags` (the photos' most common zero-shot tags). Song-pick UI tests turn it off so they never call the API.
- Done: offline song-pick study `montage/eval/songpick_study.py` + `configs/study_songs.tsv` (40 public songs, 10 per hand-labelled mood quadrant): tags vs audio vs both on the CUFED albums; mood agreement with the labels, tag-vs-audio Spearman, top songs per event type, Kendall tau.
- Results: local full `pytest -q -m 'not network'`: 221 passed, 82 skipped, 1 failed (`test_job_stop`, fails on main too on macOS).
- Next: Colab: `test_why_live` (api), run the study as a job (about 40 YouTube fetches on the spare-account cookies, approved with the plan), RESULTS.md table; then merge #15 first, this one after.
- Blockers: none.
- Heads-up: schema `TrackCandidate.why`; config `songpick.why`; CLAUDE.md section 11 now lists what the why line sends.
## 2026-11-26 ET | Andrew | phase 12.9 + 12.10 | branches phase-12-sentiment, phase-12-why
- Done: Colab (T4) testing of PRs #15 and #16. Smoke `mert` PASS; song mood calibrated on 232 DEAM songs (center 0.11/0.16, scale 0.20/0.25, in config + RESULTS); song-pick tests 89 passed incl. the real-MERT gpu test; offline study ran (40/40 songs, 133 CUFED albums, RESULTS); full `pytest -q` 297 passed, 9 skipped, 1 failed (`test_render_timing`, 46 s vs the A100's 25 s limit). Fixes on the way: Keshav's shared-cache fix cherry-picked (4742b12), gpu song-mood test copies the trained head into the test DATA_ROOT, smoke mert check through `montage.music.emotion`, study no longer caches failed fetches.
- Results: the MERT head reads energy, not valence: audio mood agrees with the hand label for upbeat 10/10 and sad 7/10 but intense 1/10 and warm 0/10 (tag vs audio Spearman arousal 0.78, valence 0.27). About 25 s per song (fetch + analysis) on a T4.
- Next: with `ANTHROPIC_API_KEY`: `test_why_live` and the smoke claude check. App test with the YouTube box ticked (Andrew). Andrew's call: weight valence lower in the audio match or raise `w_sent` (RESULTS). Then merge #15, then #16.
- Blockers: no `ANTHROPIC_API_KEY` / `YOUTUBE_COOKIES` in Colab Secrets yet.
- Heads-up: Colab gotchas: (1) the shared song cache on Drive holds fields from the phase 14 branch; `main` crashes on those songs until a `load_cached` fix like 4742b12 merges. (2) Two processes compiling librosa's numba code at once can corrupt numba's on-disk cache, after which every song analysis segfaults (on `main` too); fix: delete `*.nbi`/`*.nbc` under the librosa package. Run heavy jobs one at a time. (3) `smoke_models.py` mert check failed on `main` with transformers 5.22 (fixed in #15). (4) `colab_bootstrap.py` crashes when the runtime has no GPU (nvidia-smi missing).

## 2026-12-01 15:45 ET | Shiven | phase 15 | branch phase-15-personalize
- Done: PR #14 review (Keshav): personalization is off by default (`importance.personalize.enabled: false`) and records nothing while off, since everyone on one share link is one user. Tests: off by default records and changes nothing; the GPU pipeline test checks a recut with defaults stores nothing, then enables it. Merged main (PLAN: kept every row and decision, phase 15 checklist updated: days 1-3 and 4-7 merged).
- Next: Colab `pytest -q` on the merged branch, then merge.
- Blockers: none.
- Heads-up: `importance.personalize.enabled` now defaults to false; nothing changes for anyone unless they turn it on.
## 2026-11-25 ET | Andrew | phase 24 | branch phase-24-simple-ui-docs
- Done: docs for a simpler, calmer everyday UI (no code): new `docs/spec/24_simple_ui.md`, ROADMAP section F6, PLAN phase 24 (24.0 / 24.1 / 24.2), a Current work row and a Decision. Stages: 24.0 Gradio cleanup (3-step flow at `/`, today's full app as the team lab at `/lab`, Print Table look kept but calmer, labels unchanged); 24.1 React (TypeScript) frontend on `@gradio/client` served from the same VM and share link, with popup Spotify sign-in; 24.2 FastAPI + React only on a trigger (spec 24 section 7).
- Next: Track 4 (Keshav) reviews the PR; then 24.0 on a new branch. In 24.1, CLAUDE.md's repo map and README gain `web/`.
- Blockers: none.
- Heads-up: phase 21 (FastAPI + timeline editor) is partly back as phase 24: a React frontend yes, FastAPI only on a trigger, timeline editor still out. 24.0 adds an `e2e` pytest marker (Playwright for Python). The generate/recut/export endpoint names and the first 11 outputs stay the contract the React app will use.

## 2026-12-01 17:58 ET | Andrew | phase 24 | branch phase-24-simple-ui-docs
- Done: PR #17 revised (docs only). 24.1 is now a two-page React app on `@gradio/client`: a dashboard of past montages at `/` with a "+" card (`/new`: today's Media panel, Advanced, the optional brief, Generate; progress in the card, then the editor opens) and the editor at `/m/<id>` (video, Director, Revise, plus a Song and brief panel to switch the song and Regenerate). It is split into 24.1a (gallery backend, its own PR) and 24.1b (React). Phase 23 "My montages" gallery folded into 24.1a. Rebased onto main.
- Next: Andrew and Keshav review #17; then 24.0 on a new branch.
- Blockers: none.
- Heads-up: phase 23 (Track 4) is now part of phase 24; Keshav, please confirm in the PR. 24.1a changes the F5 decision in two ways: Gradio basic auth with a new Colab Secret `MONTAGE_APP_PASSWORD` (was "no login"), and uploads copied to new `DATA_ROOT/uploads/<user>/` (plus `DATA_ROOT/gallery/<user>.sqlite`). New gallery endpoints `list_montages`, `open_montage`, `rename_montage`, `delete_montage`, `regenerate`; the generate/recut/export contract is unchanged, and `Session`/`schemas.md` don't change. After 24.1b, the Gradio everyday page moves from `/` to `/simple`.

## 2026-12-02 02:05 ET | Andrew | repo rename | branch repo-rename-montage
- Done: the GitHub repo is now `AndrewL1698/montage` (was `bac_prototype`). GitHub Pages moved with it and the old callback URL 404s, so Connect Spotify broke. `songpick.spotify.redirect_uri` now points at `https://andrewl1698.github.io/montage/spotify/callback.html`; repo URLs in CLAUDE.md, KICKOFF.md, README, DEMO.md, spec 00/12, `colab_bootstrap.py` and `start_app.py` updated. The Colab folder stays `/content/bac_prototype` (no notebook changes).
- Next: Andrew adds the new redirect URI in the Spotify Developer Dashboard.
- Blockers: none.
- Heads-up: config value `songpick.spotify.redirect_uri` changed; Spotify sign-in fails until the new URI is in the Spotify dashboard. Old clone URLs still work (GitHub redirects), but update your remote: `git remote set-url origin https://github.com/AndrewL1698/montage`. GitHub Pages still publishes from branch `phase-12-songpick` /docs: keep that branch until Pages is switched to `main`.

## 2026-12-02 11:58 ET | Keshav | app start | branch claude/start-app-504-error-1e610c
- Done: start_app link gave 504. Cause: Gradio's share-link relay was down (status.gradio.app "Share Links: Down"); the app answered 200 on the VM. `scripts/start_app.py` now probes the gradio.live link and, if dead, starts a Cloudflare quick tunnel (`tunnel` job, cloudflared downloaded to `/content/bin`) and prints a `trycloudflare.com` link; it retries when Cloudflare answers 429 (seen once from Colab) and always relaunches the tunnel rather than trusting job state left on Drive by a recycled runtime. Tested end to end on Colab: link printed in ~30 s, login page loads through it. Unit test in `tests/test_songpick_modes.py`.
- Next: merge; nothing to change in the notebook.
- Blockers: none.
- Heads-up: new background job name `tunnel` (start_app stops it with `app`). Connect Spotify only returns to `*.gradio.live`, so it does not work on a tunnel link.
## 2026-12-02 11:52 ET | Andrew | phase 24.0 | branch phase-24-gradio-cleanup
- Done: 24.0 Gradio cleanup (spec 24 sections 2-5). `/` is the everyday flow: three steps (media with "Try with sample photos", song with "Use a sample song" and Pick a song for me, optional brief + Generate, disabled until there is media and a song); after the cut the steps fold into a summary line with Edit, and the page shows the video, Export 1080p (renders, then downloads), the run id, the Director column and Revise. Today's full app moved to `/lab` with a Run id box that reopens a cut from `/`. Calmer Print Table CSS in `theme.py`. New `tests/test_e2e_simple_ui.py` (Playwright), `e2e` marker, `pytest-playwright` pinned.
- Results: local `pytest -q -m "not network"`: 211 passed, 86 skipped (`test_job_stop` deselected: fails on main on macOS). Andrew checked the flow by hand on Colab (T4), including Pick a song for me.
- Next: Colab run of `tests/test_app.py`, `tests/test_e2e_simple_ui.py` and full `pytest -q` before merge; then 24.1a.
- Blockers: none.
- Heads-up: the app's main page is now the simple flow; the full app (Advanced, Lab tabs) is at `<link>/lab`. API: `/generate`, `/recut`, `/export` unchanged on `/`; the lab's copies are `/lab_generate`, `/lab_recut`, `/lab_export`, plus `/open_run`. New pytest marker `e2e`; new requirements `pytest-playwright`, `playwright`.

## 2026-12-02 12:09 ET | Andrew | phase 24.0 | branch phase-24-gradio-cleanup
- Done: Colab tests on a CPU runtime (GPU quota used up): phase 24 files 5 passed, 5 skipped (no GPU: `test_app.py` and the e2e full flow), 1 failed: `test_lab_page` looked for tabs inside the closed Lab accordion (test bug, fixed in dac26b5 by opening it first). The lab and phone-width e2e tests now run without a GPU (ab7e8e7). Full `pytest -q` on CPU was still running at session end.
- Next: on a GPU runtime: `tests/test_app.py`, `tests/test_e2e_simple_ui.py` (needs `python -m playwright install --with-deps chromium` and `scripts/make_fixtures.py`) and full `pytest -q`; post results on PR #19, then merge.
- Blockers: Colab GPU quota.

## 2026-12-02 12:43 ET | Andrew | phase 24.0 | branch phase-24-gradio-cleanup
- Done: no GPU anywhere, so the GPU-free parts of the checks ran locally against Gradio 6.30. API contract: every endpoint `tests/test_app.py` uses (`generate`, `recut`, `export`, `naive`, `load_pair`, `vote_*`) has the same inputs and the same outputs (first 11 for generate/recut) as on main, compared from both apps' configs. `test_app.py`'s rate-tab and password checks, run as a script against a launched branch app: pass. `tests/test_e2e_simple_ui.py` + hygiene: 6 passed, 1 skipped (the full browser flow needs the pipeline on a GPU; Andrew ran that flow by hand on a T4).
- Next: merge #19; the GPU-only tests (`test_app.py` generate/recut and too-few-files, the e2e full flow, full `pytest -q` on Colab) on the next GPU session.
- Blockers: Colab GPU quota.

## 2026-12-02 13:11 ET | Andrew | phase 24.1a | branch phase-24-gallery
- Done: 24.1a My montages backend (spec 24 section 6.1). New `montage/app/gallery.py`: a JSON list per person at `DATA_ROOT/gallery/<user>.json` (not SQLite: unreliable on the Drive mount). Generate on `/` copies uploads to `DATA_ROOT/uploads/<user>/<sha256>/<original name>` (name and file time kept for story order) and saves the montage; Recut, Regenerate and Export update the same entry; `/lab` never saves. Endpoints `list_montages`, `rename_montage`, `delete_montage` (`gr.api`), `open_montage`, `regenerate` (events on `/` that set its session state). A cover thumbnail is copied to `runs/<run>/cover.jpg`. On a share link without `APP_PASSWORD` montages are saved but every gallery endpoint refuses. Spec 24, PLAN Decisions, CLAUDE.md, README updated.
- Results: `tests/test_gallery.py` 8 passed locally against gradio 6.30 + FFmpeg (pipeline stubbed: save, uploads copied once, lab doesn't save, open after a recycle then Recut/Export, regenerate, rename, delete keeps shared uploads and demo media, locked link, password). Local `pytest -q -m "not gpu and not media and not api and not e2e"` green (`test_job_stop` deselected: fails on main on macOS).
- Next: `tests/test_app.py` and the e2e full flow on a Colab GPU; then 24.1b (spike: serve `web/dist` at `/`, move the Gradio page to `/simple`, auth cookie for `@gradio/client`).
- Blockers: none.
- Heads-up: new Drive folders `gallery/` and `uploads/` (private, blocked from serving). `/generate` and `/recut` gain one output at the end, the montage id (the first 11 are unchanged). New endpoints as above.

## 2026-12-02 13:41 ET | Andrew | phase 24.1a | branch phase-24-gallery
- Done: a teammate ran the full suite on Colab (L4) for PR #21 at 6d25d5a: 297 passed, 2 failed, 9 skipped (7 API tests without Secrets, 1 needs the MERT head on Drive, 1 timing test on request). All 8 `tests/test_gallery.py` tests passed. Fixed the two test bugs: the e2e full flow read the run id with `.runid`, which matches Gradio's Markdown wrapper and its inner `.prose` div (Playwright strict mode); it now uses `.prose.runid` (bug since 24.0, also on main). `test_keep_upload` checked the path with a hard-coded `/`, which failed on Windows; it now compares `Path` parts.
- Results: the other failure, `test_songpick_vibe.py::test_tag_lookup_live` (`network` marker), got no tags back from the live MusicBrainz lookup: flaky, unrelated to this PR.
- Next: rerun `pytest tests/test_e2e_simple_ui.py` on a Colab GPU to confirm the selector, then merge #21.
- Blockers: none.

## 2026-12-02 14:25 ET | Andrew | phase 24.1a | branch phase-24-gallery
- Done: checked the e2e selector fix on a Colab CPU runtime (2 cores, no GPU) at e2bb4c9. A one-off check (VM only, not committed) launched the app with the pipeline stubbed and clicked Generate in Chromium: `.runid` matches 2 elements (the old failure), `.prose.runid` reads the run id; 1 passed in 25 s. `tests/test_e2e_simple_ui.py` with its GPU skip turned off for the run: 4 passed; the full flow timed out (the first Generate on the real pipeline takes over 10 minutes on 2 CPU cores).
- Next: Keshav reviews #21, then merge. The full browser flow still wants one GPU run at some point (any later e2e run on a GPU covers it).
- Blockers: none.

## 2026-12-02 15:52 ET | Andrew | phase 24.1a follow-ups | branch phase-24-gallery-fixes
- Done: PR #21 merged by Keshav (e7ec15b) after a Colab L4 run at 12c2bfc: 298 passed, 1 failed (`test_tag_lookup_live`, flaky live MusicBrainz), 9 skipped; `test_everyday_flow` passes with `.prose.runid`. Windows: 224 passed. Branch `phase-24-gallery` deleted. Follow-ups from his review: a song fetched from YouTube is no longer copied to `uploads/` (the montage points at `cache/youtube_audio/<id>.m4a`, new `youtube.cached_original`); `gallery.follow` does the slow part (EDL, session, cover) before taking the lock; gallery times are UTC-aware (older rows read as UTC); spec 24 says the gallery is shared by everyone with the app password.
- Results: `tests/test_gallery.py` 11 passed locally (gradio 6.30); the 3 new tests fail on main's `gallery.py`.
- Next: merge this PR; Andrew runs the restart check (open a saved montage after a runtime recycle, time `open_montage`); then 24.1b (spike).
- Blockers: none.

## 2026-12-02 17:20 ET | Andrew | phase 24.1b | branch phase-24-react-a
- Done: restart check for 24.1a passed (Keshav, sample album, 56 files): before a restart generate 257 s, recut 73 s (L4); after Disconnect and delete runtime (back as a T4) the montage was still listed with its cover, `open_montage` took 187 s and returned the right song and title, recut 55 s, same id f93a7662 with a newer date. Claimed 24.1b (PR #23, docs only); integration branch `phase-24-react`. PR A (serving, backend, local dev, skeleton): spike passed (React at `/`, `/new`, `/m/<id>` via `demo.launch(_app=...)`, Gradio page at `/simple`, sign-in cookie works for `@gradio/client`, a server-made file passes back as an input, progress text and fraction reach the client). New `cut` JSON output, `recut_with`, `app_info`, `cancel_run` (cancel really stops the run now), `app.react_ui` flag (off), `start_app.py --react`, `scripts/build_web.py`, `scripts/dev_ui.py` + `tests/stub_pipeline.py`, `web/` skeleton (Vite, React 19, TypeScript, `@gradio/client` 2.7.2; sign-in screen; placeholder screens).
- Results: locally (no GPU) `tests/test_web_api.py` 7 passed, `tests/test_gallery.py` 11 passed; the endpoint list matches main's exactly plus `app_info`, `recut_with`, `cancel_run`, flag off or on.
- Next: PR B, the three screens with the impeccable skill (shape the dashboard, create card and editor first); PR C, Spotify popup.
- Blockers: none.
- Heads-up: new config key `app.react_ui` (false). `/generate`, `/recut`, `/open_montage`, `/regenerate` gain one more output at the end (the cut JSON; open/regenerate keep song, brief, title after it); gradio_client positions: montage id 15, cut 16. Test fixtures `stub_pipeline` and `launch` moved to `tests/conftest.py`.

## 2026-12-02 21:40 ET | Andrew | phase 24.1b | branch phase-24-react-b
- Done: PR B, the three React screens, shaped and reviewed with the impeccable skill (briefs in `.impeccable/surfaces/web-src-pages-*.md`): My montages (print tiles, rename and delete in place, Download when exported, empty, loading, locked and unreachable states), the create card (`/new`, a dialog over the dashboard: steps 1-3, Pick a song for me, Advanced, brief; uploads counted, progress and Cancel; Esc, backdrop and Back can't close it mid-run), the editor (`/m/<id>`: monitor and readout, Song and brief with Regenerate, Director, Revise with Keep/Remove, note and Recut, Export 1080p; opens at once from the card or a tile, a link shows the cover while it reopens). Shared components in `web/src/components/`; DESIGN.md and `.impeccable/design.json` extended. Backend, additive: `app_info` song-pick options, `sp_suggest_montage`. Stub media are drawn landscapes now.
- Results: `tests/test_e2e_react.py` (new, Chromium on the stub, marker `e2e`) 10 passed x4, about 16 s; `tests/test_web_api.py` 8 passed; full local suite 258 passed (`test_job_stop` deselected: known macOS failure). Finish review: 5 fixes applied (link reopen, phone progress in view, tile alignment, removed prints, upload errors). `impeccable detect` clean.
- Next: PR C (Spotify popup; Pages to main first), `start_app.py` passing unknown args through, then Keshav's GPU run before the merge to main.
- Blockers: none.
- Heads-up: new endpoint `/sp_suggest_montage(montage_id, hist_files, mode, yt_ok)`; `/app_info` gains `song_modes`, `song_mode`, `youtube`. Browser tests need Node and `pytest-playwright` (skip otherwise).
