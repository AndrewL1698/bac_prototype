import { useEffect, useState } from "react";
import { type Info, type ServerFile, type Song, type SongFor, suggestSongs, type Suggestions, useSuggestedSong } from "../api";
import { useJob } from "../hooks/useJob";
import type { Spotify } from "../hooks/useSpotify";
import { DropZone } from "./DropZone";
import { Markdown } from "./Markdown";
import { Progress } from "./Progress";
import { Button, Checkbox, Disclosure, ErrorLine, Select, SourceToggle, TextField } from "./ui";

const SONG_TYPES = "audio/*,.mp3,.wav,.m4a,.aac,.flac,.ogg";
const songName = (f: File | ServerFile | null) => (f instanceof File ? f.name : f?.orig_name ?? "");

/** "Pick a song": Upload song / Demo song, plus "Pick a song for me (Spotify)". Shared by the create card and the
 *  editor's Song and brief panel; labels as on the Gradio page. */
export function SongPicker({ info, song, onSong, songFor, spotify, disabled, connectInside = false }: {
  info: Info;
  song: Song;
  onSong: (s: Song) => void;
  songFor: SongFor;
  spotify: Spotify;
  disabled?: boolean;
  connectInside?: boolean; // the editor: Connect sits in the disclosure (the create card has it at its top)
}) {
  const [source, setSource] = useState<"upload" | "demo">(song.choice ? "demo" : "upload");
  const [mode, setMode] = useState(info.song_mode);
  const [history, setHistory] = useState<File[]>([]);
  const [youtube, setYoutube] = useState(info.youtube);
  useEffect(() => { // app_info can arrive after the card opens: take its defaults without remounting (a pick stays)
    setMode(info.song_mode);
    setYoutube(info.youtube);
  }, [info.song_mode, info.youtube]);
  const [found, setFound] = useState<Suggestions | null>(null);
  const [choice, setChoice] = useState("");
  const [note, setNote] = useState("");
  const [code, setCode] = useState("");
  const job = useJob<Suggestions | { file: ServerFile | null; note: string }>();

  function pickSource(s: "upload" | "demo") {
    setSource(s);
    onSong(s === "demo" ? { file: null, choice: info.songs[0] ?? "" } : { file: null, choice: "" });
  }

  async function suggest() {
    const r = (await job.start((p) => suggestSongs(songFor, mode, history, youtube, p))) as Suggestions | null;
    if (!r) return;
    setFound(r);
    setChoice(r.value ?? r.choices[0]?.[1] ?? "");
    setNote(r.note);
  }

  async function use() {
    const r = (await job.start((p) => useSuggestedSong(choice, youtube, p))) as { file: ServerFile | null; note: string } | null;
    if (!r) return;
    setNote(r.note);
    if (r.file) {
      setSource("upload");
      onSong({ file: r.file, choice: "" });
    }
  }

  const sources = [{ value: "upload" as const, label: "Upload song" }, { value: "demo" as const, label: "Demo song" }];
  return (
    <div className="songpicker">
      {info.songs.length > 0 && (
        <SourceToggle label="Song source" options={sources} value={source} onChange={pickSource} disabled={disabled} />
      )}
      {source === "upload" ? (
        <DropZone label="Song" prompt="Drop a song here or click to choose one" accept={SONG_TYPES}
                  files={song.file instanceof File ? [song.file] : []} disabled={disabled}
                  onFiles={(f) => onSong({ file: f[0] ?? null, choice: "" })} />
      ) : (
        <Select label="Demo song" value={song.choice} disabled={disabled}
                options={info.songs.map((s) => ({ value: s, label: s.replace(/\.[^.]+$/, "") }))}
                onChange={(v) => onSong({ file: null, choice: v })} />
      )}
      {song.file && !(song.file instanceof File) && <p className="songpicker-now">Song: {songName(song.file)}</p>}

      {info.spotify && (
        <Disclosure summary="Pick a song for me (Spotify)">
          {connectInside && !spotify.connected && (
            <Button size="sm" onClick={spotify.connect} disabled={disabled || spotify.busy}>
              Connect Spotify (it reloads this page)
            </Button>
          )}
          {!spotify.connected && (
            <p className="muted">Connect Spotify first (read-only: recent plays and top songs), then choose how to pick and press Suggest songs.</p>
          )}
          {spotify.status && <Markdown text={spotify.status} className="muted" />}
          <ErrorLine message={spotify.error} />
          <Select label="How to pick" value={mode} disabled={disabled || job.running} onChange={setMode}
                  options={info.song_modes.map(([label, value]) => ({ value, label }))} />
          {mode === "export" && (
            <DropZone label="Your Spotify history (data export JSON files)" prompt="Drop the JSON files here"
                      accept=".json" multiple files={history} onFiles={setHistory} disabled={disabled || job.running} />
          )}
          <Checkbox checked={youtube} onChange={setYoutube} disabled={disabled || job.running}
                    label="Fetch the audio of the top suggested songs from YouTube, to match how they sound (only for songs you're allowed to use)" />
          {job.running && job.progress ? (
            <Progress progress={job.progress} onCancel={job.cancel} />
          ) : (
            <Button onClick={suggest} disabled={disabled}>Suggest songs</Button>
          )}
          <ErrorLine message={job.error} />
          {found && found.choices.length > 0 && (
            <fieldset className="suggestions" disabled={disabled || job.running}>
              <legend>Suggested songs</legend>
              {found.choices.map(([label, value]) => (
                <label key={value} className="checkbox">
                  <input type="radio" name="suggested" value={value} checked={choice === value}
                         onChange={() => setChoice(value)} />
                  <span>{label}</span>
                </label>
              ))}
            </fieldset>
          )}
          {note && <Markdown text={note} />}
          {found && found.choices.length > 0 && (
            <Button onClick={use} disabled={disabled || job.running || !choice}>Use this song</Button>
          )}
          <Disclosure summary="Spotify page asked you to paste a code?">
            <TextField label="Code from the Spotify sign-in page" value={code} onChange={(e) => setCode(e.target.value)} />
            <Button size="sm" onClick={() => spotify.paste(code)} disabled={spotify.busy || !code.trim()}>Finish connecting</Button>
          </Disclosure>
        </Disclosure>
      )}
    </div>
  );
}
