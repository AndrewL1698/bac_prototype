"""Gradio app: `/` is the everyday flow (add media, pick a song, Generate, then revise); `/lab` is the full app for the
team (Advanced, under-the-hood, compare, rate). Spec: docs/spec/24_simple_ui.md.
With --react (config app.react_ui, off by default) the React app (web/, phase 24.1b) owns `/`, `/new` and `/m/<id>`
and the everyday page moves to `/simple`; both use the same endpoints.

    python -m montage.app.gradio_app --share [--port 7860] [--react]
On Colab start it through the job runner: scripts/run_job.py --name app -- python -m montage.app.gradio_app --share
"""

import argparse
import functools
import html
import json
import os
import threading
import traceback
from pathlib import Path
from types import SimpleNamespace

import gradio as gr

from montage import paths
from montage.app import gallery
from montage.app.demo_mode import demo_albums, demo_songs  # noqa: F401  (also re-exported for callers)
from montage.app.theme import CSS, THEME
from montage.features.clip_encoder import get_clip
from montage.log import get_logger
from montage.types import UserError

log = get_logger("app")
BRIEF_PLACEHOLDER = ("Warm, nostalgic summer recap. Open slow on the beach at sunrise, build through the road trip, "
                     "save the party for the drop, end on the sunset. Skip anything blurry.")
SHOT_IDLE = "*No shot selected. Click a shot in the timeline above.*"  # theme.py mutes em in the Revise panel
NO_CHANGES = "No changes yet. Keep or remove shots, or write a note."
LOCKED = ("Your montages are hidden while this app has no password: add the Colab Secret APP_PASSWORD "
          "(MONTAGE_APP_PASSWORD) and restart the app.")
SP_HOWTO = ("Press **Connect Spotify** at the top before adding photos (it reloads this page; read-only: recent "
            "plays and top songs), then choose how to pick and press **Suggest songs**.")

_cancelled: set[str] = set()  # browser sessions that pressed Cancel during a cut (cancel_run)


class Cancelled(BaseException):
    """Raised from the progress callback at the pipeline's next step. Not an Exception, so the pipeline's
    `except Exception` fallbacks can't swallow it; friendly() turns it into a message."""


def status_line(res, edl, st) -> str:
    fb = set(res.fallbacks)
    director = "Claude" if edl.plan.source == "llm" else "rules"
    emotion = "heuristic" if "emotion:heuristic" in fb else "MERT"
    imp = "heuristic" if "importance:heuristic" in fb else "learned+heuristic"
    beats = "librosa" if "beats:librosa" in fb else "Beat This!"
    return (f"Director: {director} | Emotion: {emotion} | Importance: {imp} | Beats: {beats} | "
            f"{len(edl.shots)} shots | {st.music.tempo:.0f} BPM")


def readout_html(tempo="---", shots="--", length="-:--", director="--", idle=True) -> str:
    cells = [("Tempo", f"{tempo} BPM", "lit"), ("Shots", shots, ""), ("Length", length, ""),
             ("Director", director, "word")]
    return (f'<div class="readout{" idle" if idle else ""}">'
            + "".join(f'<span><em>{k}</em><b class="{c}">{v}</b></span>' for k, v, c in cells) + "</div>")


def plan_markdown(plan, profile=None) -> str:
    lines = [f"**Vibe:** {plan.vibe or '(none)'}", f"**Rationale:** {plan.rationale}"]
    if plan.vibe_queries:
        lines.append("**Looking for:** " + ", ".join(f"`{q}`" for q in plan.vibe_queries))
    if plan.avoid_queries:
        lines.append("**Avoiding:** " + ", ".join(f"`{q}`" for q in plan.avoid_queries))
    if plan.opening_query:
        lines.append(f"**Open on:** `{plan.opening_query}`")
    if plan.closing_query:
        lines.append(f"**End on:** `{plan.closing_query}`")
    pace = "faster" if plan.pacing > 0.05 else "slower" if plan.pacing < -0.05 else "follows the music"
    lines.append(f"**Pacing:** {pace} ({plan.pacing:+.1f}); **energy bias:** {plan.energy_bias:+.1f}; "
                 f"**chronological:** {'yes' if plan.chronological else 'no'}")
    for s in plan.segments:
        where = f"section {s.section_index}" if s.anchor == "section" else s.anchor
        q = ", ".join(f"`{x}`" for x in s.content_queries) or "-"
        lines.append(f"- **{where}:** {q}; mood {s.mood}; pacing {s.pacing:+.1f}")
    if plan.exclude:
        lines.append("**Excluded:** " + ", ".join(plan.exclude))
    if plan.must_include:
        lines.append("**Must include:** " + ", ".join(plan.must_include))
    return "\n\n".join(lines)


def build_app(locked: bool = False, react: bool = False):
    """locked: the app is on a public share link without a password, so the gallery endpoints refuse.
    react: the React app (24.1b, react_app()) owns `/`, so the everyday page moves to `/simple`, unchanged."""
    from montage import pipeline
    from montage.app.storyboard import gallery_items
    from montage.music.profile import mmss

    def outputs_for(res, ui):
        edl = pipeline.load_edl(res.run_id)
        s = pipeline.session_for_run(res.run_id)
        st = pipeline.state(s)
        rd = paths.run_dir(res.run_id)
        cands = {c.id: c for c in st.media.candidates}
        shots = [sh for sh in edl.shots if sh.candidate_id in cands]
        board = [[t, cap, sh.candidate_id] for (t, cap), sh in zip(gallery_items(edl, cands), shots)]
        ui = dict(ui or {})
        # labels outlive the cut: an excluded shot drops out of the next EDL but should still read as "0:12 a003"
        labels = {**ui.get("labels", {}), **{c: " ".join(cap.split()[:2]) for _, cap, c in board}}
        # applied_* = what the last cut used; the Changes list is the difference to what the user has set since
        ui.update(session_id=s.session_id, run_id=res.run_id, selected=None, current_video=res.video_path,
                  pins=list(s.pins), excluded=list(s.excluded), applied_pins=list(s.pins),
                  applied_excluded=list(s.excluded), board=board, labels=labels)
        timings = [[k, round(v, 2)] for k, v in res.timings.items()]
        notes = "\n".join(f"- {n}" for n in s.notes_history) or "(no notes yet)"
        warn = ("\n\n" + "\n".join(f"> {n}" for n in edl.notes)) if edl.notes else ""
        return (res.video_path, status_line(res, edl, st), res.editor_note + warn, plan_markdown(edl.plan),
                json.dumps(json.loads(edl.plan.model_dump_json()), indent=1), marked(ui),
                str(rd / "curves.png") if (rd / "curves.png").exists() else None,
                str(rd / "costs.png") if (rd / "costs.png").exists() else None, timings, notes, ui,
                recut_update(ui), gr.update(interactive=True), gr.update(interactive=True), *pin_buttons(ui),
                SHOT_IDLE,
                readout_html(f"{st.music.tempo:.0f}", len(edl.shots), mmss(edl.shots[-1].end) if edl.shots else "-:--",
                             "Claude" if edl.plan.source == "llm" else "Built-in", idle=False),
                gr.update(variant="secondary"),  # once a cut exists, Recut is the primary action
                None, changes_html(ui), "", restore_update(ui),  # shot frame, Changes, note box (sent), put-back
                ui.get("montage_id", ""), cut_json(res, edl, st, s, ui))

    def cut_json(res, edl, st, s, ui):
        """Everything the React editor shows for one cut (24.1b). File paths are under runs/ or the thumbnail
        scratch folder, which the app serves at /gradio_api/file=<path>."""
        by_id = {sh.candidate_id: sh for sh in edl.shots}
        m = gallery.get(ui["montage_id"]) if ui.get("montage_id") else None
        return {"run_id": res.run_id, "montage_id": m.id if m else "", "title": m.title if m else "",
                "song": Path(s.song_path).stem, "brief": m.brief if m else "", "video": res.video_path,
                "tempo": round(st.music.tempo), "length_s": round(edl.shots[-1].end, 1) if edl.shots else 0.0,
                "director": "Claude" if edl.plan.source == "llm" else "Built-in", "editor_note": res.editor_note,
                "warnings": list(edl.notes), "notes": list(s.notes_history), "plan_md": plan_markdown(edl.plan),
                "shots": [{"candidate_id": c, "label": ui["labels"][c], "thumb": t, "start": by_id[c].start,
                           "end": by_id[c].end, "kind": by_id[c].kind, "reason": by_id[c].reason}
                          for t, _, c in ui["board"]],
                "pins": list(s.pins), "excluded": list(s.excluded), "labels": ui["labels"]}

    def outputs_for_run(run_id, ui):
        from montage.types import RunResult
        p = paths.data_root() / "runs" / run_id / "result.json"
        return outputs_for(RunResult.model_validate_json(p.read_text(encoding="utf-8")), ui)

    def marked(ui):
        # caption = "0:04 a002" (+ " · kept" / " · out"): the timecode always fits; theme.py keys marks off the suffix
        pins, excl = ui.get("pins", []), ui.get("excluded", [])
        return [(t, ui["labels"][c] + (" · kept" if c in pins else " · out" if c in excl else ""))
                for t, _, c in ui.get("board", [])]

    def changes(ui):
        lab = lambda c: ui.get("labels", {}).get(c, c)  # noqa: E731
        p, e = ui.get("pins", []), ui.get("excluded", [])
        ap, ae = ui.get("applied_pins", []), ui.get("applied_excluded", [])
        return ([f"Keep {lab(c)}" for c in p if c not in ap] + [f"Stop keeping {lab(c)}" for c in ap if c not in p]
                + [f"Remove {lab(c)}" for c in e if c not in ae] + [f"Put back {lab(c)}" for c in ae if c not in e])

    def changes_html(ui):
        # a live region so screen readers hear each Keep/Remove; "Removed earlier" is the undo path after a recut
        rows, lab = changes(ui), ui.get("labels", {})
        gone = [lab.get(c, c) for c in ui.get("applied_excluded", []) if c in ui.get("excluded", [])]
        body = (f"<ul>{''.join(f'<li>{html.escape(r)}</li>' for r in rows)}</ul>" if rows
                else f'<p class="idle">{NO_CHANGES}</p>')
        if gone:
            body += f'<p class="idle">Removed earlier: {html.escape(", ".join(gone))}</p>'
        return f'<div role="status" aria-live="polite">{body}</div>'

    def restore_update(ui):
        return gr.update(interactive=bool(ui.get("excluded")))

    def recut_update(ui):
        n = len(changes(ui))
        return gr.update(value=f"Recut · {n} change{'s' * (n > 1)}" if n else "Recut", interactive=True)

    def pin_buttons(ui):
        c = ui.get("selected")
        return (gr.update(value="Stop keeping" if c in ui.get("pins", []) else "Keep", interactive=bool(c)),
                gr.update(value="Put back" if c in ui.get("excluded", []) else "Remove", interactive=bool(c)))

    def friendly(fn):
        @functools.wraps(fn)  # keeps the signature so Gradio still injects gr.Progress
        def wrapped(*a, **k):
            try:
                return fn(*a, **k)
            except UserError as e:
                raise gr.Error(str(e), title="Can't make that video")
            except Cancelled:
                raise gr.Error("Cancelled.", title="Cancelled")
            except gr.Error:
                raise
            except Exception as e:  # noqa: BLE001
                log.error("unexpected error: %s\n%s", e, traceback.format_exc())
                raise gr.Error(f"Something went wrong ({type(e).__name__}). See the app log.")
        return wrapped

    def reporter(progress, request):
        """The pipeline's progress callback. Gradio can't stop a running handler, so Cancel (cancel_run) is checked
        here: the run stops at its next step and nothing is saved."""
        sid = getattr(request, "session_hash", None)
        _cancelled.discard(sid)

        def report(f, msg):
            if sid in _cancelled:
                _cancelled.discard(sid)
                raise Cancelled
            progress(f, desc=msg)
        return report

    def cancel_run(request: gr.Request) -> None:
        """Stop this browser session's running Generate, Regenerate, Recut or Open at its next step."""
        _cancelled.add(request.session_hash)

    def media_list(files, album):
        return [str(paths.data_root() / "demo" / album)] if album else [f if isinstance(f, str) else f.name
                                                                         for f in (files or [])]

    def song_path(song_file, song_choice):
        return str(paths.data_root() / "demo" / "songs" / song_choice) if song_choice else song_file

    def generate_fn(save: bool):
        """save: the everyday page keeps uploads on Drive and saves the montage (spec 24 section 6.1); /lab doesn't."""
        @friendly
        def on_generate(files, album, song_file, song_choice, brief, seed, target_len, excerpt_start, thumbs, system,
                        ui, request: gr.Request = None, progress=gr.Progress()):
            from montage import config
            media, song = media_list(files, album), song_path(song_file, song_choice)
            if not media:
                raise UserError("Add photos and videos, or pick a demo album.")
            if not song:
                raise UserError("Add a song, or pick a demo song.")
            if save:
                progress(0.01, desc="saving your uploads")
                media, song = [gallery.keep_upload(p) for p in media], gallery.keep_upload(song)
            over = {}
            if target_len:
                over["target_length_s"] = float(min(60, max(45, target_len)))
            if excerpt_start not in (None, ""):
                over.update(excerpt_hint="custom", excerpt_start_s=float(excerpt_start))
            with config.override({"director.send_thumbnails": bool(thumbs)}):
                res = pipeline.generate(media, song, brief or "", seed=int(seed or 0), system=system or "full",
                                        progress=reporter(progress, request), overrides=over or None)
            if save:
                ui = {**(ui or {}), "montage_id": gallery.save_new(res.run_id, brief or "").id}
            return outputs_for(res, ui)
        return on_generate

    # Recut and Export update the saved montage when there is one (never on /lab: its cuts have no montage_id)
    @friendly
    def on_recut(note, ui, request: gr.Request = None, progress=gr.Progress()):
        ui = ui or {}
        if not ui.get("session_id"):
            raise UserError("Generate a cut first.")
        res = pipeline.recut(ui["session_id"], note=note or None, pins=ui.get("pins"), excluded=ui.get("excluded"),
                             progress=reporter(progress, request))
        if ui.get("montage_id"):
            gallery.follow(ui["montage_id"], res.run_id)
        return outputs_for(res, ui)

    def on_recut_with(note, pins, excluded, ui, request: gr.Request = None, progress=gr.Progress()):
        ui = {**(ui or {}), "pins": [str(c) for c in pins or []], "excluded": [str(c) for c in excluded or []]}
        return on_recut(note, ui, request, progress)

    @friendly
    def on_export(ui, progress=gr.Progress()):
        if not (ui or {}).get("run_id"):
            raise UserError("Generate a cut first.")
        video = pipeline.export(ui["run_id"], progress=lambda f, m: progress(f, desc=m))
        if ui.get("montage_id"):
            gallery.mark_exported(ui["montage_id"], ui["run_id"])
        return gr.update(value=video, visible=True)

    # ---- Phase 24.1a: My montages endpoints (the React dashboard and editor call these) ----
    def unlocked():
        if locked:
            raise UserError(LOCKED)

    def montage_extras(m):
        return Path(m.song_path).stem, m.brief, m.title

    @friendly
    def on_open_montage(montage_id, request: gr.Request = None, progress=gr.Progress()):
        unlocked()
        m = gallery.get(montage_id)
        # after a runtime recycle this rebuilds the session from the cached features (with progress)
        pipeline.state(pipeline.session_for_run(m.latest_run), reporter(progress, request))
        return *outputs_for_run(m.latest_run, {"montage_id": m.id}), *montage_extras(m)

    @friendly
    def on_regenerate(montage_id, song_file, song_choice, brief, request: gr.Request = None, progress=gr.Progress()):
        # a new song can't be a recut: a fresh generate on the same media, kept in the same montage
        unlocked()
        m = gallery.get(montage_id)
        song = song_path(song_file, song_choice)
        song = gallery.keep_upload(song) if song else m.song_path
        res = pipeline.generate(m.media_paths, song, brief or "", progress=reporter(progress, request))
        m = gallery.follow(m.id, res.run_id, brief=brief or "") or m
        return *outputs_for(res, {"montage_id": m.id}), *montage_extras(m)

    @friendly
    def list_montages() -> list[dict]:
        """My montages, most recently changed first."""
        unlocked()
        return gallery.listing()

    @friendly
    def rename_montage(montage_id: str, title: str) -> list[dict]:
        """Rename a montage; returns the updated list."""
        unlocked()
        gallery.rename(montage_id, title)
        return gallery.listing()

    @friendly
    def delete_montage(montage_id: str) -> list[dict]:
        """Delete a montage with its cuts and uploads no other montage uses; returns the updated list."""
        unlocked()
        gallery.delete(montage_id)
        return gallery.listing()

    def app_info() -> dict:
        """What the React create card offers: demo albums and songs, Spotify sign-in and its options (as on the
        Gradio page), and whether montages are hidden (a share link without a password)."""
        from montage.config import get_config
        from montage.songpick import spotify
        sp = get_config().songpick
        return {"albums": albums, "songs": songs, "spotify": spotify.is_configured(), "locked": locked,
                "song_modes": [list(m) for m in songpick_ui.MODE_CHOICES], "song_mode": sp.default_mode,
                "youtube": sp.youtube.enabled}

    @friendly
    def on_naive(ui, progress=gr.Progress()):
        if not (ui or {}).get("session_id"):
            raise UserError("Generate a cut first.")
        s = pipeline.load_session(ui["session_id"])
        progress(0.3, desc="planning the naive cut")
        edl = pipeline.plan_edit(s, s.plan_history[-1], seed=0, system="naive")
        progress(0.6, desc="rendering")
        return pipeline.render_edl(edl), ui.get("current_video")

    def on_select(ui, evt: gr.SelectData):
        ui = dict(ui or {})
        if not ui.get("run_id"):
            return SHOT_IDLE, ui, *pin_buttons(ui), None
        thumb, _, cid = ui["board"][evt.index]
        shot = next(sh for sh in pipeline.load_edl(ui["run_id"]).shots if sh.candidate_id == cid)
        ui.update(selected=cid, selected_idx=evt.index)
        # engine scores stay in the Lab's score chart; the card says it in words
        return (f"**{mmss(shot.start)}** {shot.asset_id} · {shot.kind}  \nWhy: {shot.reason}", ui, *pin_buttons(ui),
                thumb)

    def toggle(kind):
        def fn(ui):
            ui = dict(ui or {})
            c = ui.get("selected")
            if not c:
                return gr.update(), ui, gr.update(), *pin_buttons(ui), gr.update(), gr.update()
            lst = list(ui.get(kind, []))
            other = "excluded" if kind == "pins" else "pins"
            if c in lst:
                lst.remove(c)
            else:
                lst.append(c)
                ui[other] = [x for x in ui.get(other, []) if x != c]
            ui[kind] = lst
            return revised(ui)
        return fn

    def revised(ui):
        return (changes_html(ui), ui, gr.update(value=marked(ui), selected_index=ui.get("selected_idx")),
                *pin_buttons(ui), recut_update(ui), restore_update(ui))

    def put_back_all(ui):
        ui = dict(ui or {})
        ui["excluded"] = []
        return revised(ui)

    def pick_source(src):
        # clear the hidden input so it can never silently win in on_generate
        if not src.startswith("Demo"):
            return gr.update(visible=True), gr.update(visible=False, value="")
        return gr.update(visible=False, value=None), gr.update(visible=True)

    def on_load_pair(rs):
        import random
        from montage.app.demo_mode import demo_root, load_pairs
        pairs = load_pairs()
        if not pairs:
            raise gr.Error("No vote pairs yet: run demo_mode --prepare first.", title="Nothing to rate")
        rs = dict(rs or {})
        k = rs.get("next", 0) % len(pairs)
        pr = pairs[k]
        a = (str(demo_root() / "vote" / pr["a"]), pr["a_system"])
        b = (str(demo_root() / "vote" / pr["b"]), pr["b_system"])
        left, right = (a, b) if random.random() < 0.5 else (b, a)
        rs.update(next=k + 1, pair_id=pr["pair_id"], left_system=left[1], right_system=right[1], voted=False)
        return left[0], right[0], "Watch both, then vote.", rs

    def vote_handler(choice):
        def fn(name, rs):
            from montage.eval.vote import analyze, record_vote, summary_line
            rs = dict(rs or {})
            if not rs.get("pair_id"):
                return "Load a pair first.", rs
            if rs.get("voted"):
                return "Already counted. Load another pair to vote again.", rs
            record_vote(name, rs["pair_id"], rs["left_system"], rs["right_system"], choice)
            rs["voted"] = True
            return f"Thanks! Votes so far: {summary_line(analyze())}", rs
        return fn

    # ---- Pick a song for me (phase 12): Spotify sign-in -> suggestions -> opt-in YouTube audio ----
    from montage.app import songpick_ui

    @friendly
    def on_sp_connect(page_url):
        return songpick_ui.connect(page_url)

    def on_sp_load(sp, request: gr.Request):
        new, msg = songpick_ui.on_page_load(dict(request.query_params) if request else {})
        return (new if new is not None else sp), msg

    @friendly
    def on_sp_paste(text):
        return songpick_ui.paste_code(text)

    @friendly
    def on_sp_suggest(files, album, hist_files, sp, mode, yt_ok, progress=gr.Progress()):
        progress(0.02, desc="reading your photos")
        hist = [f if isinstance(f, str) else f.name for f in (hist_files or [])]
        choices, pick, md = songpick_ui.suggest(media_list(files, album), hist or None, sp, mode,
                                                progress=lambda f, m: progress(f, desc=m), youtube_ok=bool(yt_ok))
        return gr.Radio(choices=choices, value=choices[0][1] if choices else None), pick, md

    @friendly
    def on_sp_suggest_montage(montage_id, hist_files, sp, mode, yt_ok, progress=gr.Progress()):
        """Pick a song for me in the React editor: the saved montage's own media (on Drive, never sent back)."""
        unlocked()
        m = gallery.get(montage_id)
        return on_sp_suggest(m.media_paths, "", hist_files, sp, mode, yt_ok, progress)

    @friendly
    def on_sp_use(choice, pick, yt_ok, progress=gr.Progress()):
        progress(0.2, desc="finding the song on YouTube")
        path, md = songpick_ui.use_song(choice, pick, bool(yt_ok))
        if path is None:  # fetch off or blocked: keep the Song box as it is, show the manual route
            return gr.update(), gr.update(), md, gr.update()
        return path, "", md, "Upload song"  # show the Song box the picked song lands in

    # ---- Phase 24.0: the everyday page `/` (three steps, then the cut) and the team lab `/lab` (today's full app) ----
    def can_generate(files, album, song_file, song_choice):
        return gr.update(interactive=bool(media_list(files, album)) and bool(song_file or song_choice))

    def summary_md(files, album, song_file, song_choice, brief):
        if album:
            n = sum(1 for p in (paths.data_root() / "demo" / album).iterdir() if p.is_file() and p.name[0] != ".")
        else:
            n = len(files or [])
        brief = (brief or "").strip()
        about = f'"{brief[:60]}…"' if len(brief) > 60 else f'"{brief}"' if brief else "no brief"
        return f"{n} photos and videos · {Path(song_choice or song_file or '').stem} · {about}"

    def run_line(ui):
        return f"run {(ui or {}).get('run_id', '')}"

    def after_cut(files, album, song_file, song_choice, brief, ui):
        # the steps fold into a one-line summary; the cut and its Revise panel take the page
        return (summary_md(files, album, song_file, song_choice, brief), gr.update(visible=True),
                gr.update(visible=False), gr.update(visible=True), run_line(ui))

    @friendly
    def on_open_run(run_id, ui):
        run_id = (run_id or "").strip()
        if not run_id.replace("_", "").replace("-", "").isalnum() or not (paths.data_root() / "runs" / run_id /
                                                                           "result.json").exists():
            raise UserError("No run with that id. Copy it from under the video on the main page.")
        return outputs_for_run(run_id, ui)

    def pick_links(src):
        demo_on = src.startswith("Demo")
        return gr.update(visible=not demo_on), gr.update(visible=demo_on)

    def step(n, title):
        gr.Markdown(f'<span class="num">{n}</span>{title}', elem_classes="step-title")

    def songpick_panel(c, how_to):
        with gr.Accordion("Pick a song for me (Spotify)", open=False):
            gr.Markdown(how_to)
            from montage.config import get_config as _cfg
            c.sp_mode = gr.Radio(label="How to pick", choices=songpick_ui.MODE_CHOICES, value=_cfg().songpick.default_mode)
            c.sp_hist = gr.File(label="Your Spotify history (data export JSON files)", file_count="multiple",
                                file_types=[".json"], visible=_cfg().songpick.default_mode == "export")
            c.sp_yt = gr.Checkbox(label="Fetch the audio of the top suggested songs from YouTube, to match how "
                                        "they sound (only for songs you're allowed to use)",
                                  value=_cfg().songpick.youtube.enabled)
            c.sp_suggest = gr.Button("Suggest songs")
            c.sp_choice = gr.Radio(label="Suggested songs", choices=[])
            c.sp_md = gr.Markdown("")
            c.sp_use = gr.Button("Use this song")
            with gr.Accordion("Spotify page asked you to paste a code?", open=False):
                c.sp_code = gr.Textbox(label="Code from the Spotify sign-in page")
                c.sp_code_btn = gr.Button("Finish connecting")

    def advanced_panel(c):
        c.seed = gr.Number(label="Seed", value=0, precision=0)
        c.target_len = gr.Number(label="Target length (0 = auto, 45-60)", value=0, precision=0)
        c.excerpt_start = gr.Textbox(label="Excerpt start override (seconds, blank = auto)", value="")
        c.thumbs = gr.Checkbox(label="Let the director see thumbnails", value=False)
        c.system = gr.Dropdown(choices=["full", "naive", "beat_random", "greedy"], value="full", label="System")

    def monitor(c):
        c.video = gr.Video(label="Preview", show_label=False, interactive=False, elem_id="monitor")
        c.readout = gr.HTML(readout_html(), elem_id="readout")

    def director_notes(c):
        c.note_md = gr.Markdown("Your editor's note about each cut shows up here.", elem_id="editor-note")
        c.notes_md = gr.Markdown("(no notes yet)", elem_classes="muted")
        with gr.Accordion("The plan", open=False):
            c.plan_md = gr.Markdown("")

    def revise_panel(c, visible=True):
        # the whole revise loop in one panel, in task order: pick a shot, keep/remove it, note, recut
        with gr.Column(elem_id="timeline", elem_classes="ws-panel", visible=visible) as c.revise:
            gr.Markdown('Revise<span class="hint">pick a shot, keep or remove it, add a note, then recut</span>',
                        elem_classes="panel-title")
            c.gallery = gr.Gallery(label="Storyboard", show_label=False, rows=1, height=114, object_fit="cover",
                                   allow_preview=False, buttons=[], elem_id="strip")
            with gr.Row(elem_id="revise"):
                with gr.Column(scale=4, min_width=280):
                    gr.Markdown("Selected shot", elem_classes="signpost")
                    with gr.Row():
                        c.shot_img = gr.Image(type="filepath", interactive=False, show_label=False, buttons=[],
                                              elem_id="shot-card", scale=1, min_width=140)
                        with gr.Column(scale=1, min_width=140):
                            c.shot_md = gr.Markdown(SHOT_IDLE, elem_id="shot-why")
                            with gr.Row():
                                c.pin_btn = gr.Button("Keep", size="sm", interactive=False, min_width=90)
                                c.excl_btn = gr.Button("Remove", size="sm", interactive=False, min_width=90)
                with gr.Column(scale=4, min_width=240):
                    c.note_box = gr.Textbox(label="Note for the editor", lines=4, elem_id="note-box",
                                            placeholder="slower at the start, more of the beach…")
                with gr.Column(scale=3, min_width=220):
                    gr.Markdown("Changes", elem_classes="signpost")
                    # Recut first: its label carries the count, so it stays above the fold however long the list gets
                    c.recut_btn = gr.Button("Recut", variant="primary", interactive=False)
                    c.changes_out = gr.HTML(changes_html({}), elem_id="changes")
                    c.restore_btn = gr.Button("Put back removed shots", size="sm", interactive=False)

    def under_the_hood(c):
        c.curves = gr.Image(label="Music curves and cuts", type="filepath")
        c.costs = gr.Image(label="Per-shot score components", type="filepath")
        c.timings = gr.Dataframe(headers=["stage", "seconds"], label="Stage timings")
        with gr.Accordion("Director's plan (JSON)", open=False):
            c.plan_json = gr.Code(language="json")

    def wire(c, api=""):
        """Events both pages share. `api` prefixes the endpoint names: they must be unique across pages, and the
        everyday page keeps the contract names (generate, recut, export)."""
        # first 11 outputs are the /generate and /recut API contract (tests/test_app.py indexes them); append only
        outs = [c.video, c.status, c.note_md, c.plan_md, c.plan_json, c.gallery, c.curves, c.costs, c.timings,
                c.notes_md, c.ui, c.recut_btn, c.exp_btn, c.naive_btn, c.pin_btn, c.excl_btn, c.shot_md, c.readout,
                c.gen_btn, c.shot_img, c.changes_out, c.note_box, c.restore_btn, c.montage_id, c.cut]
        revise_outs = [c.changes_out, c.ui, c.gallery, c.pin_btn, c.excl_btn, c.recut_btn, c.restore_btn]
        c.media_src.change(pick_source, [c.media_src], [c.files, c.album])
        c.song_src.change(pick_source, [c.song_src], [c.song_file, c.song_choice])
        # Drop ?spotify_code=&state= from the address bar once read: a refresh would retry a used-up code.
        demo.load(on_sp_load, [c.sp_state], [c.sp_state, c.sp_status]).then(
            None, None, None, js="() => { history.replaceState(null, '', location.pathname); }")
        c.sp_connect.click(on_sp_connect, [c.sp_url_in], [c.sp_url_out, c.sp_status],
                           js="(u) => window.location.href.split('?')[0].split('#')[0]"
                           ).success(None, [c.sp_url_out], None, js="(u) => { if (u) { window.location.href = u; } }")
        c.sp_code_btn.click(on_sp_paste, [c.sp_code], [c.sp_state, c.sp_status])
        c.sp_mode.change(lambda m: gr.update(visible=m == "export"), [c.sp_mode], [c.sp_hist])
        c.sp_suggest.click(on_sp_suggest, [c.files, c.album, c.sp_hist, c.sp_state, c.sp_mode, c.sp_yt],
                           [c.sp_choice, c.sp_pick, c.sp_md])
        c.sp_use.click(on_sp_use, [c.sp_choice, c.sp_pick, c.sp_yt], [c.song_file, c.song_choice, c.sp_md, c.song_src])
        # one pipeline run of each kind at a time across both pages (concurrency_id), as with one page before
        gen = c.gen_btn.click(generate_fn(save=not api),
                              [c.files, c.album, c.song_file, c.song_choice, c.brief, c.seed, c.target_len,
                               c.excerpt_start, c.thumbs, c.system, c.ui], outs,
                              api_name=api + "generate", show_progress_on=c.video, concurrency_id="generate")
        # progress shows on the monitor only, not on every output panel (export's own output starts hidden)
        rec = c.recut_btn.click(on_recut, [c.note_box, c.ui], outs, api_name=api + "recut", show_progress_on=c.video,
                                concurrency_id="recut")
        exp = c.exp_btn.click(on_export, [c.ui], [c.export_file], api_name=api + "export", show_progress_on=c.video,
                              concurrency_id="export")
        c.gallery.select(on_select, [c.ui], [c.shot_md, c.ui, c.pin_btn, c.excl_btn, c.shot_img])
        c.pin_btn.click(toggle("pins"), [c.ui], revise_outs)
        c.excl_btn.click(toggle("excluded"), [c.ui], revise_outs)
        c.restore_btn.click(put_back_all, [c.ui], revise_outs)
        return outs, gen, rec, exp

    def page_state(c):
        c.ui, c.sp_state, c.sp_pick = gr.State({}), gr.State({}), gr.State(None)
        c.sp_url_in, c.sp_url_out = gr.Textbox(visible=False), gr.Textbox(visible=False)
        c.montage_id = gr.Textbox(visible=False)  # last output of generate/recut: the saved montage ('' on /lab)
        c.cut = gr.JSON(visible=False)  # the whole cut as plain JSON, for the React editor (cut_json)

    albums, songs = demo_albums(), demo_songs()

    def everyday_page():
        """The three steps, then the cut and its Revise panel. At `/`, or at `/simple` when React owns `/`."""
        c = SimpleNamespace()
        page_state(c)
        with gr.Column(elem_id="home-head"):
            gr.Markdown("# Montage\nYou direct, the music sets the timing, the system does the rest.",
                        elem_id="wordmark")
            if react:
                gr.Markdown("[My montages](/)")
        with gr.Row(visible=False, elem_id="summary", equal_height=True) as c.summary_row:
            c.summary = gr.Markdown("")
            c.edit_btn = gr.Button("Edit", elem_classes="link", scale=0, min_width=60)
        with gr.Column(elem_id="steps") as c.steps:
            # Connecting reloads the page (Spotify sends the browser back), so it comes before step 1
            with gr.Row(elem_id="connect", equal_height=True):
                c.sp_connect = gr.Button("Connect Spotify (for song suggestions)", size="sm", scale=0, min_width=260)
                gr.Markdown("Have Spotify? Connect first: it reloads this page.", elem_classes="muted")
            c.sp_status = gr.Markdown("")
            step(1, "Add photos and videos")
            c.files = gr.File(label="Photos and videos", file_count="multiple", height=140, elem_id="media")
            c.album = gr.Dropdown(choices=[""] + albums, value="", label="Demo album", visible=False)
            with gr.Row(visible=bool(albums)):
                c.sample_media = gr.Button("Try with sample photos", elem_classes="link", scale=0, min_width=60)
                c.own_media = gr.Button("Use my own photos", elem_classes="link", visible=False, scale=0,
                                        min_width=60)
            step(2, "Pick a song")
            c.song_file = gr.Audio(label="Song", type="filepath", elem_id="song")
            c.song_choice = gr.Dropdown(choices=[""] + songs, value="", label="Demo song", visible=False)
            with gr.Row(visible=bool(songs)):
                c.sample_song = gr.Button("Use a sample song", elem_classes="link", scale=0, min_width=60)
                c.own_song = gr.Button("Use my own song", elem_classes="link", visible=False, scale=0, min_width=60)
            songpick_panel(c, SP_HOWTO)
            step(3, "Director's brief (optional)")
            c.brief = gr.Textbox(label="Director's brief", show_label=False, lines=3, placeholder=BRIEF_PLACEHOLDER,
                                 elem_id="brief")
            c.gen_btn = gr.Button("Generate", variant="primary", interactive=False, elem_id="generate")
        with gr.Row(visible=False, elem_id="result") as c.result:
            with gr.Column(scale=8, min_width=320, elem_id="monitor-col"):
                monitor(c)
                with gr.Row(elem_id="export-row", equal_height=True):
                    c.run_md = gr.Markdown("", elem_classes="runid")
                    c.exp_btn = gr.Button("Export 1080p", interactive=False, scale=0, min_width=150)
            with gr.Column(scale=4, min_width=260, elem_classes="ws-panel"):
                gr.Markdown("Director", elem_classes="panel-title")
                director_notes(c)
        revise_panel(c, visible=False)
        # still endpoint inputs or outputs (the /generate contract), so they exist here, hidden, with defaults
        with gr.Column(visible=False):
            c.media_src = gr.Radio(["Upload media", "Demo album"], value="Upload media")
            c.song_src = gr.Radio(["Upload song", "Demo song"], value="Upload song")
            advanced_panel(c)
            c.status = gr.Markdown("")
            under_the_hood(c)
            c.naive_btn = gr.Button("Render naive cut", interactive=False)
            c.export_file = gr.File(label="1080p export")

        outs, gen, rec, exp = wire(c)
        # My montages (24.1a): API only for now; the React app (24.1b) is their UI. open_montage and regenerate
        # are events on this page because they set its session state, which the next /recut and /export use.
        with gr.Column(visible=False):
            c.m_id, c.m_song, c.m_brief, c.m_title = (gr.Textbox() for _ in range(4))
            c.m_open, c.m_regen = gr.Button("Open montage"), gr.Button("Regenerate")
        extras = [c.m_song, c.m_brief, c.m_title]
        c.m_open.click(on_open_montage, [c.m_id], outs + extras, api_name="open_montage", concurrency_id="generate")
        c.m_regen.click(on_regenerate, [c.m_id, c.song_file, c.song_choice, c.brief], outs + extras,
                        api_name="regenerate", concurrency_id="generate")
        for fn in (list_montages, rename_montage, delete_montage, app_info, cancel_run):
            gr.api(fn, api_name=fn.__name__)
        # 24.1b: the React editor keeps Keep/Remove in the browser and sends them with the Recut
        with gr.Column(visible=False):
            c.r_pins, c.r_excluded, c.r_btn = gr.JSON(), gr.JSON(), gr.Button("Recut with")
        c.r_btn.click(on_recut_with, [c.note_box, c.r_pins, c.r_excluded, c.ui], outs, api_name="recut_with",
                      concurrency_id="recut")
        c.sp_suggest_m = gr.Button("Suggest songs for a montage", visible=False)
        c.sp_suggest_m.click(on_sp_suggest_montage, [c.m_id, c.sp_hist, c.sp_state, c.sp_mode, c.sp_yt],
                             [c.sp_choice, c.sp_pick, c.sp_md], api_name="sp_suggest_montage")
        c.sample_media.click(lambda: ("Demo album", albums[0]), None, [c.media_src, c.album])
        c.own_media.click(lambda: "Upload media", None, [c.media_src])
        c.sample_song.click(lambda: ("Demo song", songs[0]), None, [c.song_src, c.song_choice])
        c.own_song.click(lambda: "Upload song", None, [c.song_src])
        c.media_src.change(pick_links, [c.media_src], [c.sample_media, c.own_media])
        c.song_src.change(pick_links, [c.song_src], [c.sample_song, c.own_song])
        for box in (c.files, c.album, c.song_file, c.song_choice):
            box.change(can_generate, [c.files, c.album, c.song_file, c.song_choice], [c.gen_btn])
        # show the monitor at once, so the first Generate's progress has somewhere to appear
        c.gen_btn.click(lambda: gr.update(visible=True), None, [c.result], queue=False, api_visibility="private")
        gen.success(after_cut, [c.files, c.album, c.song_file, c.song_choice, c.brief, c.ui],
                    [c.summary, c.summary_row, c.steps, c.revise, c.run_md])
        gen.failure(lambda ui: gr.update(visible=bool((ui or {}).get("run_id"))), [c.ui], [c.result])
        rec.success(run_line, [c.ui], [c.run_md])
        c.edit_btn.click(lambda: gr.update(visible=True), None, [c.steps])
        # Export renders the 1080p file, then the browser downloads it (no file box)
        exp.success(None, [c.export_file], None, js="""(f) => { if (f && f.url) { const a = document.createElement('a');
            a.href = f.url; a.download = f.orig_name || 'montage.mp4'; document.body.appendChild(a); a.click();
            a.remove(); } }""")

    with gr.Blocks(title="Montage: AI music video editor", fill_width=True) as demo:
        if react:  # shadowed by the React app (react_app()); only seen when web/dist was not served
            gr.Markdown("# Montage\nThe everyday page is at [/simple](/simple).")
        else:
            everyday_page()
    if react:
        with demo.route("Simple", "/simple", show_in_navbar=False):
            everyday_page()

    with demo.route("Lab", "/lab", show_in_navbar=False):
        c = SimpleNamespace()
        page_state(c)
        with gr.Row(elem_id="topbar", equal_height=True):
            gr.Markdown("# Montage lab\nThe full app for the team: Advanced, Under the hood, Compare, Rate.",
                        elem_id="wordmark")
            # a run made on / (its id is under the video there) reopens here with its storyboard and Revise
            c.run_in = gr.Textbox(placeholder="Run id", show_label=False, container=False, scale=0, min_width=240)
            c.open_btn = gr.Button("Open", scale=0, min_width=80)
            c.exp_btn = gr.Button("Export 1080p", interactive=False, scale=0, min_width=150)
        with gr.Row(elem_id="workspace"):
            with gr.Column(scale=3, min_width=260, elem_classes="ws-panel"):
                gr.Markdown("Media", elem_classes="panel-title")
                # Connecting reloads the page (Spotify sends the browser back), so it comes before the uploads
                c.sp_connect = gr.Button("Connect Spotify (for song suggestions)", size="sm")
                c.sp_status = gr.Markdown("")
                # the source radios only show when demo media exists; they keep exactly one input live
                c.media_src = gr.Radio(["Upload media", "Demo album"], value="Upload media", show_label=False,
                                       container=False, visible=bool(albums))
                c.files = gr.File(label="Photos and videos", file_count="multiple", height=140)
                c.album = gr.Dropdown(choices=[""] + albums, value="", label="Demo album", visible=False)
                c.song_src = gr.Radio(["Upload song", "Demo song"], value="Upload song", show_label=False,
                                      container=False, visible=bool(songs))
                c.song_file = gr.Audio(label="Song", type="filepath", elem_id="song")
                c.song_choice = gr.Dropdown(choices=[""] + songs, value="", label="Demo song", visible=False)
                songpick_panel(c, SP_HOWTO)
                with gr.Accordion("Advanced", open=False):
                    advanced_panel(c)
            with gr.Column(scale=6, min_width=420, elem_id="monitor-col"):
                monitor(c)
                c.export_file = gr.File(label="1080p export", visible=False)
            with gr.Column(scale=3, min_width=280, elem_classes="ws-panel"):
                gr.Markdown("Director", elem_classes="panel-title")
                c.brief = gr.Textbox(label="Director's brief", lines=4, placeholder=BRIEF_PLACEHOLDER, elem_id="brief")
                c.gen_btn = gr.Button("Generate", variant="primary")
                director_notes(c)
        revise_panel(c)
        with gr.Accordion("Lab", open=False, elem_id="lab"):
            c.status = gr.Markdown("")
            with gr.Tab("Under the hood"):
                under_the_hood(c)
            with gr.Tab("Compare"):
                c.naive_btn = gr.Button("Render naive cut", interactive=False)
                with gr.Row():
                    naive_video = gr.Video(label="Naive cut (random shots, fixed 2 s cuts)")
                    cur_video = gr.Video(label="Current cut")
            with gr.Tab("Rate"):
                gr.Markdown("Which cut is better? Two versions of the same album and song; the order is random.")
                rate_state = gr.State({})
                with gr.Row():
                    rater = gr.Textbox(label="Your name (optional)", scale=3)
                    load_pair = gr.Button("Load a pair", scale=1)
                with gr.Row():
                    left_video = gr.Video(label="Left")
                    right_video = gr.Video(label="Right")
                with gr.Row():
                    left_btn = gr.Button("Left better")
                    tie_btn = gr.Button("Tie")
                    right_btn = gr.Button("Right better")
                vote_md = gr.Markdown("")

        outs, *_ = wire(c, api="lab_")
        c.open_btn.click(on_open_run, [c.run_in, c.ui], outs, api_name="open_run", show_progress_on=c.video)
        c.naive_btn.click(on_naive, [c.ui], [naive_video, cur_video], api_name="naive", show_progress_on=naive_video)
        load_pair.click(on_load_pair, [rate_state], [left_video, right_video, vote_md, rate_state], api_name="load_pair")
        for btn, choice in ((left_btn, "left"), (tie_btn, "tie"), (right_btn, "right")):
            btn.click(vote_handler(choice), [rater, rate_state], [vote_md, rate_state], api_name=f"vote_{choice}")
    return demo


def served_paths() -> tuple[list[str], list[str]]:
    """(allowed, blocked) for demo.launch. Serve only generated outputs (videos/plots in runs/, storyboard
    thumbnails). Never the whole Drive folder or /content: /content/montage_env.sh holds the API key and the
    share link is public. Fetched YouTube songs (cache/youtube_audio) stay private: the app plays a temp copy."""
    allowed = [str(paths.data_root() / "runs"), str(paths.scratch_dir("thumbs")),
               str(paths.data_root() / "demo" / "vote"), str(paths.data_root() / "demo" / "backups")]
    blocked = [str(paths.COLAB_ENV_FILE), str(paths.data_root() / "sessions"), str(paths.data_root() / "jobs"),
               str(paths.cache_dir("youtube_audio")), str(paths.data_root() / "uploads"),
               str(paths.data_root() / "gallery")]
    return allowed, blocked


WEB_DIST = paths.REPO_ROOT / "web" / "dist"


def react_app(dist: Path = WEB_DIST):
    """24.1b: the app to pass as demo.launch(_app=...). It serves the React build (web/, `npm run build`) at /, /new
    and /m/<id>; Gradio then adds its own routes to the same app (/simple, /lab, /gradio_api, /login), so the React
    page, the API and the sign-in cookie share one origin. Routes added first win, so ours shadow Gradio's `/`.
    `_app` is a private launch parameter (gradio is pinned): tests/test_web_api.py checks it still works."""
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    from gradio.routes import App
    app = App()

    def index():  # no-cache: a rebuilt app shows up on the next load; the hashed files under /ui cache as usual
        return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})
    for route in ("/", "/new", "/m/{montage_id}"):
        app.add_api_route(route, index, include_in_schema=False)
    app.mount("/ui", StaticFiles(directory=dist / "ui"), name="react")
    return app


def main(argv: list[str] | None = None) -> int:
    from montage.config import get_config
    paths.load_colab_env()
    cfg = get_config().app
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", default=False)
    ap.add_argument("--port", type=int, default=cfg.port)
    ap.add_argument("--host", default="0.0.0.0", help="127.0.0.1 keeps a laptop's app off the local network")
    ap.add_argument("--react", action=argparse.BooleanOptionalAction, default=cfg.react_ui,
                    help="serve the React app at / (config app.react_ui)")
    args = ap.parse_args(argv)
    react = args.react and (WEB_DIST / "index.html").exists()
    if args.react and not react:
        print("React app not built (no web/dist): serving the Gradio page at / instead. "
              "Build it with: cd web && npm ci && npm run build", flush=True)
    # Optional password (Colab Secret APP_PASSWORD -> MONTAGE_APP_PASSWORD via the bootstrap). Never logged.
    # Without one, a public share link still saves montages but won't list or open them (spec 24 section 6.1).
    pw = os.environ.get("MONTAGE_APP_PASSWORD") or None
    auth = (os.environ.get("MONTAGE_APP_USER") or "montage", pw) if pw else None
    demo = build_app(locked=args.share and not pw, react=react)
    demo.queue(default_concurrency_limit=1)
    allowed, blocked = served_paths()
    demo.launch(share=args.share, server_name=args.host, server_port=args.port, prevent_thread_lock=True,
                theme=THEME, css=CSS, _app=react_app() if react else None,
                allowed_paths=allowed, blocked_paths=blocked, show_error=True, auth=auth,
                auth_message="Montage demo: sign in with the username and password you set." if auth else None)
    threading.Thread(target=get_clip, daemon=True).start()  # preload CLIP in background so first generate saves ~10-20 s
    url = getattr(demo, "share_url", None) or getattr(demo, "local_url", None) or f"http://127.0.0.1:{args.port}"
    paths.atomic_write(paths.jobs_dir() / "app.url", url + "\n")
    print(f"APP URL: {url} (password {'on' if auth else 'off'}; {'React app' if react else 'Gradio page'} at /)",
          flush=True)
    demo.block_thread()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
