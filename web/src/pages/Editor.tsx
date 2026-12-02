import { type KeyboardEvent, useEffect, useRef, useState } from "react";
import { Link, useLocation, useNavigate, useParams } from "react-router";
import {
  type Cut, exportVideo, fileUrl, holds, listMontages, openMontage, recut, regenerate, renameMontage, type Song,
  type Tile,
} from "../api";
import { Markdown } from "../components/Markdown";
import { Monitor, Readout } from "../components/Monitor";
import { Print, type PrintState } from "../components/Print";
import { Progress } from "../components/Progress";
import { SongPicker } from "../components/SongPicker";
import { Button, ErrorLine, Panel, TextArea, TextField, TopBar } from "../components/ui";
import { useInfo } from "../context";
import { mmss } from "../format";
import { useJob } from "../hooks/useJob";
import { useSpotify } from "../hooks/useSpotify";
import "./editor.css";

const NO_SONG: Song = { file: null, choice: "" };
const NO_INFO = { albums: [], songs: [], spotify: false, locked: false, song_modes: [], song_mode: "", youtube: false };

/** What the user changed since the last cut, in words (as on the Gradio page). */
function changesFrom(cut: Cut, pins: string[], excluded: string[]): string[] {
  const name = (c: string) => cut.labels[c] ?? c;
  return [
    ...pins.filter((c) => !cut.pins.includes(c)).map((c) => `Keep ${name(c)}`),
    ...cut.pins.filter((c) => !pins.includes(c)).map((c) => `Stop keeping ${name(c)}`),
    ...excluded.filter((c) => !cut.excluded.includes(c)).map((c) => `Remove ${name(c)}`),
    ...cut.excluded.filter((c) => !excluded.includes(c)).map((c) => `Put back ${name(c)}`),
  ];
}

function BackLink() {
  return (
    <Link to="/" className="back" aria-label="My montages">
      <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
        <path d="M10 3.5 5.5 8l4.5 4.5" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round"
              strokeLinejoin="round" />
      </svg>
      <span className="back-text">My montages</span>
    </Link>
  );
}

export default function Editor() {
  const { id = "" } = useParams();
  const location = useLocation();
  const navigate = useNavigate();
  const handed = location.state as { cut?: Cut; tile?: Tile } | null;
  const info = useInfo() ?? NO_INFO;
  const spotify = useSpotify();
  const job = useJob<Cut>();
  const exporting = useJob<{ url: string; name: string }>();

  const [cut, setCut] = useState<Cut | null>(null);
  // the dashboard tile (cover, title, song) shows while the montage reopens: handed over, or looked up for a link
  const [tile, setTile] = useState<Tile | null>(handed?.tile ?? null);
  const [title, setTitle] = useState(handed?.tile?.title ?? handed?.cut?.title ?? "");
  const [renaming, setRenaming] = useState(false);
  const [renameError, setRenameError] = useState("");
  const [pins, setPins] = useState<string[]>([]);
  const [excluded, setExcluded] = useState<string[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const [song, setSong] = useState<Song>(NO_SONG);
  const [brief, setBrief] = useState("");
  const strip = useRef<HTMLDivElement>(null);
  const monitor = useRef<HTMLDivElement>(null);

  function land(c: Cut, keepSelection = false) {
    setCut(c);
    setTitle(c.title);
    setPins(c.pins);
    setExcluded(c.excluded);
    setBrief(c.brief);
    setSong(NO_SONG);
    setNote("");
    if (!keepSelection) setSelected(null);
    else setSelected((s) => (s && c.shots.some((x) => x.candidate_id === s) ? s : null));
  }

  /** Make sure this tab's server session holds this montage (Recut and Export work on it). */
  async function hold(): Promise<boolean> {
    if (holds(id)) return true;
    const c = await job.start((p) => openMontage(id, p));
    if (c) land(c);
    return c !== null;
  }

  useEffect(() => {
    const given = handed?.cut;
    let live = true; // StrictMode (dev) mounts twice: the first, cancelled open must not send us away
    if (!handed?.tile && !handed?.cut)
      listMontages().then((tiles) => {
        const t = tiles.find((x) => x.id === id);
        if (!live || !t) return;
        setTile(t);
        setTitle((now) => now || t.title);
      }, () => {});
    if (given && given.montage_id === id && holds(id)) land(given);
    else // a montage that can't be opened (deleted, a bad link) or a cancelled reopen goes back to My montages
      void hold().then((ok) => live && !ok && navigate("/", { replace: true, state: { notice: job.lastError() } }));
    return () => { live = false; };
  }, [id]); // eslint-disable-line react-hooks/exhaustive-deps

  const changes = cut ? changesFrom(cut, pins, excluded) : [];
  const songChanged = song.file !== null || song.choice !== "";
  const regenPending = cut !== null && (songChanged || brief.trim() !== cut.brief.trim());
  const busy = job.running || exporting.running;
  const ready = cut !== null && !busy;
  const shot = cut?.shots.find((s) => s.candidate_id === selected) ?? null;
  const removedEarlier = cut ? cut.excluded.filter((c) => excluded.includes(c)).map((c) => cut.labels[c] ?? c) : [];

  function toggle(kind: "pins" | "excluded") {
    if (!selected) return;
    const [list, setList, other, setOther] = kind === "pins"
      ? [pins, setPins, excluded, setExcluded] as const
      : [excluded, setExcluded, pins, setPins] as const;
    if (list.includes(selected)) setList(list.filter((c) => c !== selected));
    else {
      setList([...list, selected]);
      setOther(other.filter((c) => c !== selected));
    }
  }

  /** On a phone the monitor (where progress and Cancel show) is far above the buttons: bring it into view. */
  function showProgress() {
    if (!matchMedia("(max-width: 720px)").matches) return;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    monitor.current?.scrollIntoView({ block: "start", behavior: still ? "auto" : "smooth" });
  }

  async function doRecut() {
    showProgress();
    if (!(await hold())) return;
    const c = await job.start((p) => recut(note, pins, excluded, p));
    if (c) land(c, true);
  }

  async function doRegenerate() {
    showProgress();
    const c = await job.start((p) => regenerate(id, song, brief, p));
    if (c) land(c);
  }

  async function doExport() {
    showProgress();
    if (!(await hold())) return;
    const f = await exporting.start(exportVideo);
    if (!f) return;
    const a = document.createElement("a");
    a.href = f.url;
    a.download = `${title || f.name.replace(/\.mp4$/, "")}.mp4`;
    document.body.append(a);
    a.click();
    a.remove();
  }

  async function saveTitle(next: string) {
    try {
      const tiles = await renameMontage(id, next);
      setTitle(tiles.find((t) => t.id === id)?.title ?? next); // the server tidies it (spaces, 80 characters)
      setRenaming(false);
      setRenameError("");
    } catch (e) {
      setRenameError(e instanceof Error ? e.message : String(e));
    }
  }

  function onStripKey(e: KeyboardEvent<HTMLDivElement>) {
    if (!cut || (e.key !== "ArrowRight" && e.key !== "ArrowLeft")) return;
    e.preventDefault();
    const i = cut.shots.findIndex((s) => s.candidate_id === selected);
    const next = cut.shots[Math.min(cut.shots.length - 1, Math.max(0, i + (e.key === "ArrowRight" ? 1 : -1)))];
    setSelected(next.candidate_id);
    strip.current?.querySelector<HTMLButtonElement>(`[data-id="${next.candidate_id}"]`)?.focus();
  }

  const printState = (c: string): PrintState => (pins.includes(c) ? "kept" : excluded.includes(c) ? "out" : "open");
  const cover = tile?.cover ? fileUrl(tile.cover) : null;
  const running = job.progress ?? exporting.progress;

  return (
    <div className="editor">
      <TopBar>
        <div className="editor-title">
          <BackLink />
          {renaming ? (
            <form className="rename" onSubmit={(e) => { e.preventDefault(); void saveTitle(String(new FormData(e.currentTarget).get("title"))); }}>
              <TextField label="Title" hideLabel name="title" defaultValue={title} maxLength={80} autoFocus
                         onKeyDown={(e) => { if (e.key === "Escape") { setRenaming(false); setRenameError(""); } }} />
              <Button size="sm" type="submit">Save</Button>
              <Button size="sm" variant="link" onClick={() => { setRenaming(false); setRenameError(""); }}>Cancel</Button>
            </form>
          ) : (
            <>
              <h1>{title || "Montage"}</h1>
              <Button size="sm" variant="link" onClick={() => setRenaming(true)} disabled={!cut}>Rename</Button>
            </>
          )}
        </div>
        <Button onClick={doExport} disabled={!ready}>Export 1080p</Button>
      </TopBar>
      {renameError && <div className="editor-notice"><ErrorLine message={renameError} /></div>}

      <main className="workspace">
        <div className="col-monitor" ref={monitor}>
          <Monitor video={cut ? fileUrl(cut.video) : null} poster={cover}
                   busy={running && <Progress progress={running} onCancel={job.running ? job.cancel : undefined} />} />
          <Readout cutKey={cut?.run_id} tempo={cut?.tempo} shots={cut?.shots.length} length={cut?.length_s}
                   director={cut?.director} />
          <ErrorLine message={job.error || exporting.error} />
        </div>

        <Panel title="Song and brief" className="col-song">
          <p className="now">Now: <strong>{cut?.song ?? tile?.song ?? "…"}</strong></p>
          <SongPicker info={info} song={song} onSong={setSong} songFor={{ montageId: id }} spotify={spotify}
                      disabled={!ready} connectInside />
          <TextArea label="Director's brief" rows={4} value={brief} disabled={!ready}
                    placeholder="Warm, nostalgic summer recap…" onChange={(e) => setBrief(e.target.value)} />
          <Button variant={regenPending ? "primary" : "secondary"} onClick={doRegenerate}
                  disabled={!ready || !regenPending}>
            Regenerate
          </Button>
          <p className="muted small">
            {regenPending
              ? changes.length > 0 ? "A new cut from the same photos. Your Keep and Remove changes won't carry over." : "A new cut from the same photos."
              : "Change the song or the brief to Regenerate."}
          </p>
        </Panel>

        <Panel title="Director" className="col-director">
          {cut ? (
            <>
              <p className="editor-note">{cut.editor_note}</p>
              {cut.warnings.map((w) => <p key={w} className="muted small">{w}</p>)}
              {cut.notes.length > 0 ? (
                <ul className="notes" aria-label="Your notes">{cut.notes.map((n, i) => <li key={i}>{n}</li>)}</ul>
              ) : (
                <p className="muted small">No notes yet.</p>
              )}
              <details className="disclosure">
                <summary><span className="chevron" aria-hidden="true" />The plan</summary>
                <div className="disclosure-body"><Markdown text={cut.plan_md} /></div>
              </details>
            </>
          ) : (
            <p className="muted small">Your editor's note about each cut shows up here.</p>
          )}
        </Panel>

        <Panel title="Revise" hint="pick a shot, keep or remove it, add a note, then recut" className="col-revise">
          {cut ? (
            <div className="strip" ref={strip} role="group" aria-label="Shots" onKeyDown={onStripKey}>
              {cut.shots.map((s) => (
                <button key={s.candidate_id} type="button" className="strip-shot" data-id={s.candidate_id}
                        aria-pressed={s.candidate_id === selected} disabled={!ready}
                        tabIndex={s.candidate_id === (selected ?? cut.shots[0]?.candidate_id) ? 0 : -1}
                        onClick={() => setSelected(s.candidate_id === selected ? null : s.candidate_id)}>
                  <Print src={fileUrl(s.thumb)} caption={s.label} state={printState(s.candidate_id)}
                         selected={s.candidate_id === selected} />
                </button>
              ))}
            </div>
          ) : (
            <p className="muted small strip-empty">{job.running ? "Your shots come back as prints in a moment." : "No shots yet."}</p>
          )}
          <div className="dock">
            <div className="dock-col">
              <h3 className="dock-label">Selected shot</h3>
              {shot ? (
                <div className="shot">
                  <Print size="card" src={fileUrl(shot.thumb)} caption={shot.label} state={printState(shot.candidate_id)} />
                  <div className="shot-why">
                    <p><strong>{mmss(shot.start)}</strong> {cut?.labels[shot.candidate_id]?.split(" ")[1]} · {shot.kind}</p>
                    <p className="muted small">Why: {shot.reason}</p>
                    <div className="shot-actions">
                      <Button size="sm" onClick={() => toggle("pins")} disabled={!ready}>
                        {pins.includes(shot.candidate_id) ? "Stop keeping" : "Keep"}
                      </Button>
                      <Button size="sm" onClick={() => toggle("excluded")} disabled={!ready}>
                        {excluded.includes(shot.candidate_id) ? "Put back" : "Remove"}
                      </Button>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="shot-empty"><p>No shot selected. Click a shot in the timeline above.</p></div>
              )}
            </div>
            <div className="dock-col">
              <TextArea label="Note for the editor" rows={4} value={note} disabled={!ready}
                        placeholder="slower at the start, more of the beach…" onChange={(e) => setNote(e.target.value)} />
            </div>
            <div className="dock-col">
              <h3 className="dock-label">Changes</h3>
              <Button variant={regenPending ? "secondary" : "primary"} onClick={doRecut} disabled={!ready}>
                {changes.length ? `Recut · ${changes.length} change${changes.length > 1 ? "s" : ""}` : "Recut"}
              </Button>
              <div role="status" aria-live="polite" className="changes">
                {changes.length > 0 ? (
                  <ul>{changes.map((c) => <li key={c}>{c}</li>)}</ul>
                ) : (
                  <p className="muted small">No changes yet. Keep or remove shots, or write a note.</p>
                )}
                {removedEarlier.length > 0 && <p className="muted small">Removed earlier: {removedEarlier.join(", ")}</p>}
              </div>
              <Button size="sm" onClick={() => setExcluded([])} disabled={!ready || excluded.length === 0}>
                Put back removed shots
              </Button>
            </div>
          </div>
        </Panel>
      </main>
    </div>
  );
}
