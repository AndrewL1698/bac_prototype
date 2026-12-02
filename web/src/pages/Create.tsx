import { type MouseEvent, useEffect, useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router";
import { type Cut, generate, type Info, type Media, type Song } from "../api";
import { DropZone } from "../components/DropZone";
import { Markdown } from "../components/Markdown";
import { Progress } from "../components/Progress";
import { SongPicker } from "../components/SongPicker";
import { Button, Checkbox, Disclosure, ErrorLine, Select, SourceToggle, Step, TextArea, TextField } from "../components/ui";
import { useInfo } from "../context";
import { useJob } from "../hooks/useJob";
import { useSpotify } from "../hooks/useSpotify";
import "./create.css";

// as BRIEF_PLACEHOLDER in montage/app/gradio_app.py
const BRIEF_PLACEHOLDER = "Warm, nostalgic summer recap. Open slow on the beach at sunrise, build through the road trip, "
  + "save the party for the drop, end on the sunset. Skip anything blurry.";
const SOURCES = [{ value: "upload" as const, label: "Upload media" }, { value: "demo" as const, label: "Demo album" }];
const NO_INFO: Info = {
  albums: [], songs: [], spotify: false, locked: false, song_modes: [], song_mode: "", youtube: false,
};

// Back while generating: a duplicate history entry absorbs it (the URL stays /new, so the card stays mounted)
const hold = () => history.pushState(history.state, "");
const dropHold = () => new Promise<void>((done) => {
  addEventListener("popstate", () => done(), { once: true });
  history.back();
});

/** "New montage": media, song and brief in a dialog over My montages, with its own URL so Back closes it. */
export default function Create() {
  const loaded = useInfo();
  const info = loaded ?? NO_INFO;
  const navigate = useNavigate();
  const location = useLocation();
  const spotify = useSpotify();
  const job = useJob<Cut>();
  const running = job.running;
  const dialog = useRef<HTMLDialogElement>(null);
  const pressedOnBackdrop = useRef(false);

  const [source, setSource] = useState<"upload" | "demo">("upload");
  const [files, setFiles] = useState<File[]>([]);
  const [album, setAlbum] = useState("");
  const [song, setSong] = useState<Song>({ file: null, choice: "" });
  const [targetLength, setTargetLength] = useState("0");
  const [excerptStart, setExcerptStart] = useState("");
  const [thumbs, setThumbs] = useState(false);
  const [seed, setSeed] = useState("0");
  const [brief, setBrief] = useState("");

  useEffect(() => {
    const d = dialog.current;
    if (!d || d.open) return;
    d.showModal();
    d.focus(); // the card itself, not its first button: the title is read out and no ring lights up
  }, []);

  const media: Media = source === "demo" ? { files: [], album } : { files, album: "" };
  const hasMedia = media.files.length > 0 || media.album !== "";
  const hasSong = song.file !== null || song.choice !== "";
  const missing = !hasMedia && !hasSong ? "Add photos and videos and a song to Generate."
    : !hasMedia ? "Add photos and videos to Generate."
    : !hasSong ? "Pick a song to Generate." : "";

  const close = () => (location.key !== "default" ? navigate(-1) : navigate("/", { replace: true }));

  function pickSource(s: "upload" | "demo") {
    setSource(s);
    if (s === "demo" && !album) setAlbum(info.albums[0] ?? "");
  }

  async function makeCut() {
    hold();
    addEventListener("popstate", hold);
    const advanced = {
      targetLength: Number(targetLength) || 0, excerptStart: excerptStart.trim(), thumbs, seed: Number(seed) || 0,
    };
    const cut = await job.start((onProgress) => generate(media, song, brief, advanced, onProgress));
    removeEventListener("popstate", hold);
    await dropHold();
    if (cut) navigate(`/m/${cut.montage_id}`, { replace: true, state: { cut } });
  }

  // Esc and the backdrop close the card, except while it generates (Cancel is the way out then)
  function onBackdrop(e: MouseEvent<HTMLDialogElement>) {
    if (e.type === "mousedown") pressedOnBackdrop.current = e.target === e.currentTarget;
    else if (pressedOnBackdrop.current && e.target === e.currentTarget && !running) close();
  }

  return (
    <dialog ref={dialog} className="create" tabIndex={-1} aria-labelledby="create-title"
            onMouseDown={onBackdrop} onClick={onBackdrop}
            onCancel={(e) => { e.preventDefault(); if (!running) close(); }}
            onClose={() => (running ? dialog.current?.showModal() : close())}>
      <header className="create-head">
        <h2 id="create-title">New montage</h2>
        <button type="button" className="create-close" aria-label="Close" onClick={close} disabled={running}>
          <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
            <path d="M3.5 3.5l9 9M12.5 3.5l-9 9" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
          </svg>
        </button>
      </header>

      <div className="create-scroll">
        <fieldset className="create-body" disabled={running}>
          {info.spotify && (
            <div className="create-spotify">
              {!spotify.connected && (
                <div className="create-connect">
                  <Button size="sm" onClick={spotify.connect} disabled={spotify.busy}>
                    Connect Spotify (for song suggestions)
                  </Button>
                  <p className="muted">Have Spotify? Connect first: it reloads this page.</p>
                </div>
              )}
              {spotify.status && <Markdown text={spotify.status} className="muted" />}
              <ErrorLine message={spotify.error} />
            </div>
          )}

          <section className="create-step">
            <Step n={1}>Add photos and videos</Step>
            {info.albums.length > 0 && (
              <SourceToggle label="Media source" options={SOURCES} value={source} onChange={pickSource}
                            disabled={running} />
            )}
            {source === "upload" ? (
              <DropZone label="Photos and videos" prompt="Drop photos and videos here or click to choose them"
                        accept="image/*,video/*" multiple files={files} onFiles={setFiles} disabled={running} />
            ) : (
              <Select label="Demo album" value={album} onChange={setAlbum} disabled={running}
                      options={info.albums.map((a) => ({ value: a, label: a }))} />
            )}
          </section>

          <section className="create-step">
            <Step n={2}>Pick a song</Step>
            {/* remounted once app_info arrives: the picker takes its defaults (song modes, YouTube opt-in) from it */}
            <SongPicker key={loaded ? "info" : "none"} info={info} song={song} onSong={setSong} songFor={{ media }}
                        spotify={spotify} disabled={running} />
          </section>

          <Disclosure summary="Advanced">
            <TextField label="Target length (0 = auto, 45-60)" type="number" min={0} step={1} inputMode="numeric"
                       value={targetLength} onChange={(e) => setTargetLength(e.target.value)} />
            <TextField label="Excerpt start override (seconds, blank = auto)" inputMode="decimal"
                       value={excerptStart} onChange={(e) => setExcerptStart(e.target.value)} />
            <Checkbox label="Let the director see thumbnails" checked={thumbs} onChange={setThumbs} disabled={running} />
            <TextField label="Seed" type="number" step={1} inputMode="numeric"
                       value={seed} onChange={(e) => setSeed(e.target.value)} />
          </Disclosure>

          <section className="create-step">
            <Step n={3}>Director's brief (optional)</Step>
            <TextArea label="Director's brief" hideLabel rows={3} placeholder={BRIEF_PLACEHOLDER}
                      value={brief} onChange={(e) => setBrief(e.target.value)} />
          </section>
        </fieldset>
      </div>

      <footer className="create-foot">
        <ErrorLine message={job.error} />
        {running && job.progress ? (
          <Progress progress={job.progress} onCancel={job.cancel} />
        ) : (
          <div className="create-go">
            {missing && <p className="muted">{missing}</p>}
            <Button variant="primary" onClick={makeCut} disabled={!!missing}>Generate</Button>
          </div>
        )}
      </footer>
    </dialog>
  );
}
