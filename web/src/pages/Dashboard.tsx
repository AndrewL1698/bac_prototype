import { useEffect, useRef, useState } from "react";
import { Link, useLocation } from "react-router";
import { deleteMontage, fileUrl, listMontages, renameMontage, type Tile } from "../api";
import { Print } from "../components/Print";
import { Button, ErrorLine, TopBar, Wordmark } from "../components/ui";
import { mmss, shortDate } from "../format";
import "./dashboard.css";

type Open = { id: string; mode: "rename" | "delete" } | null;

/** My montages: every montage as a print on the table, newest first (the server sorts). */
export default function Dashboard() {
  const [tiles, setTiles] = useState<Tile[] | null>(null);
  const [error, setError] = useState("");
  const [open, setOpen] = useState<Open>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const notice = (useLocation().state as { notice?: string } | null)?.notice ?? ""; // the editor's, e.g. a deleted montage

  const load = () => {
    setError("");
    listMontages().then(setTiles, (e: Error) => setError(e.message));
  };
  useEffect(load, []);

  // the only refusal is a share link without a password (the server says how to fix it); anything else is the network
  const locked = error.includes("APP_PASSWORD");
  const empty = tiles?.length === 0;
  // one red at a time: the empty print's button, or Delete while confirming, takes it from the top bar
  const quiet = empty || open?.mode === "delete";

  const update = (next: Tile[]) => {
    if (open && !next.some((t) => t.id === open.id)) heading.current?.focus(); // the tile is gone
    setTiles(next);
    setOpen(null);
  };

  return (
    <>
      <TopBar>
        <Wordmark />
        <Link to="/new" className={`btn ${quiet ? "btn-secondary" : "btn-primary"}`}>+ New montage</Link>
      </TopBar>
      <main className="dash">
        <h1 ref={heading} tabIndex={-1}>My montages</h1>
        {!error && <ErrorLine message={notice} />}
        {error ? (
          locked ? <ErrorLine message={error} />
            : <ErrorLine message="Can't reach the app. Check that it's still running, then try again." onRetry={load} />
        ) : !tiles ? (
          <ul className="dash-grid" aria-busy="true" aria-label="Loading your montages">
            {[0, 1, 2, 3].map((i) => <li key={i} className="dash-ghost" aria-hidden="true"><div /></li>)}
          </ul>
        ) : empty ? (
          <div className="dash-empty">
            <Link to="/new" className="btn btn-primary">+ New montage</Link>
            <p>Your montages appear here as prints after you Generate.</p>
          </div>
        ) : (
          <ul className="dash-grid">
            {tiles.map((t) => (
              <MontageTile key={t.id} t={t} mode={open?.id === t.id ? open.mode : null}
                           onMode={(mode) => setOpen(mode && { id: t.id, mode })} onList={update} />
            ))}
          </ul>
        )}
      </main>
    </>
  );
}

function MontageTile({ t, mode, onMode, onList }: {
  t: Tile;
  mode: "rename" | "delete" | null;
  onMode: (mode: "rename" | "delete" | null) => void;
  onList: (tiles: Tile[]) => void;
}) {
  const [title, setTitle] = useState(t.title);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const li = useRef<HTMLLIElement>(null);
  const was = useRef(mode);

  // focus moves to Keep when confirming, and back to the button that opened rename/delete on close
  useEffect(() => {
    const focus = mode === "delete" ? "keep" : !mode && was.current;
    const here = document.activeElement === document.body || li.current?.contains(document.activeElement);
    if (focus && here) li.current?.querySelector<HTMLElement>(`[data-focus="${focus}"]`)?.focus();
    was.current = mode;
  }, [mode]);

  const start = (next: "rename" | "delete") => {
    setTitle(t.title);
    setError("");
    onMode(next);
  };
  const act = (request: Promise<Tile[]>) => {
    setBusy(true);
    request.then(onList, (e: Error) => setError(e.message)).finally(() => setBusy(false));
  };

  const print = (
    <Print size="tile" src={t.cover ? fileUrl(t.cover) : null} state={t.exported ? "exported" : "open"}
           caption={mode === "rename" ? "" : t.title}>
      {mode === "rename" && (
        <input className="dash-rename" type="text" aria-label="Title" value={title} maxLength={80} autoFocus
               onFocus={(e) => e.target.select()} readOnly={busy} onChange={(e) => setTitle(e.target.value)}
               onKeyDown={(e) => {
                 if (e.key === "Enter") act(renameMontage(t.id, title));
                 if (e.key === "Escape") onMode(null);
               }} />
      )}
    </Print>
  );

  return (
    <li ref={li} className="dash-tile">
      {mode === "rename" ? print : <Link to={`/m/${t.id}`} state={{ tile: t }} className="dash-open">{print}</Link>}
      {mode === "delete" ? (
        <div className="dash-confirm">
          <p>Delete "{t.title}"? Its cuts and uploads go too.</p>
          <div className="dash-actions">
            <Button variant="primary" size="sm" disabled={busy} onClick={() => act(deleteMontage(t.id))}>Delete</Button>
            <Button data-focus="keep" size="sm" disabled={busy} onClick={() => onMode(null)}>Keep</Button>
          </div>
        </div>
      ) : (
        <>
          <p className="dash-meta">
            <span className="dash-song">{t.song}</span>
            <span className="dash-when">{mmss(t.length_s)} · {shortDate(t.date)}{t.exported && " · Exported"}</span>
          </p>
          <div className="dash-actions">
            {mode === "rename" ? (
              <>
                <Button variant="link" disabled={busy} onClick={() => act(renameMontage(t.id, title))}>Save</Button>
                <Button variant="link" disabled={busy} onClick={() => onMode(null)}>Cancel</Button>
              </>
            ) : (
              <>
                <Button data-focus="rename" variant="link" onClick={() => start("rename")}>Rename</Button>
                {t.exported && t.video && <a className="btn btn-link" href={fileUrl(t.video)} download>Download</a>}
                <Button data-focus="delete" variant="link" onClick={() => start("delete")}>Delete</Button>
              </>
            )}
          </div>
        </>
      )}
      {mode && <ErrorLine message={error} />}
    </li>
  );
}
