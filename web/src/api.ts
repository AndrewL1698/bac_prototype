// Every call the React app makes to the Montage server (montage/app/gradio_app.py), in one place.
// One Client per tab = one Gradio session: the cut that Recut and Export work on lives in it, as on the Gradio page.
import { Client, FileData, prepare_files } from "@gradio/client";

export type Tile = {
  id: string;
  title: string;
  song: string;
  length_s: number;
  date: string; // ISO, UTC
  exported: boolean;
  cover: string | null; // server paths: show them with fileUrl()
  video: string | null; // the 1080p export, once there is one
};

export type Shot = {
  candidate_id: string;
  label: string; // "0:04 a002"
  thumb: string;
  start: number;
  end: number;
  kind: string;
  reason: string;
};

// gradio_app.cut_json: one cut, as the editor shows it
export type Cut = {
  run_id: string;
  montage_id: string;
  title: string;
  song: string;
  brief: string;
  video: string;
  tempo: number;
  length_s: number;
  director: string;
  editor_note: string;
  warnings: string[];
  notes: string[];
  plan_md: string;
  shots: Shot[];
  pins: string[];
  excluded: string[];
  labels: Record<string, string>; // every shot named so far, removed ones too
};

export type Info = {
  albums: string[];
  songs: string[];
  spotify: boolean; // Spotify sign-in is set up on the server
  locked: boolean; // a share link without a password: montages are hidden
  song_modes: [string, string][]; // Pick a song for me: [label, value]
  song_mode: string;
  youtube: boolean; // default of the YouTube opt-in
};
export type Progress = { message: string; fraction: number | null };
export type Job<T> = { result: Promise<T>; cancel: () => Promise<void> };
export const CANCELLED = "Cancelled"; // the error a cancelled job rejects with

// files the server lets the app show: runs/ (videos, covers) and the storyboard thumbnails
export const fileUrl = (path: string) => "/gradio_api/file=" + path.split("/").map(encodeURIComponent).join("/");

// ---- sign-in (Gradio's own /login; its cookie then lets the client in) ----

export async function signedIn(): Promise<boolean> {
  const r = await fetch("/gradio_api/login_check", { credentials: "same-origin" });
  return r.ok;
}

export async function signIn(username: string, password: string): Promise<boolean> {
  const r = await fetch("/login", {
    method: "POST",
    credentials: "same-origin",
    body: new URLSearchParams({ username, password }),
  });
  return r.ok;
}

let client: Promise<Client> | null = null;
function connect(): Promise<Client> {
  client ??= Client.connect(location.origin, { events: ["data", "status"] }).catch((e) => {
    client = null; // try again next time (e.g. the app was restarting)
    throw e;
  });
  return client;
}

// ---- calls ----

function errorText(message: unknown): string {
  return typeof message === "string" && message ? message : "Something went wrong. See the app log.";
}

type Args = unknown[] | ((c: Client, isCancelled: () => boolean) => Promise<unknown[]>);

/** Run an endpoint, reporting its progress (gr.Progress) and queue position; resolves with its outputs.
 *  `args` may be a function, for inputs that need uploading first (it gets the client and a cancelled check). */
function run(endpoint: string, args: Args, onProgress?: (p: Progress) => void): Job<unknown[]> {
  let job: ReturnType<Client["submit"]> | null = null;
  let cancelled = false;
  const result = (async () => {
    const c = await connect();
    const data = typeof args === "function" ? await args(c, () => cancelled) : args;
    if (cancelled) throw new Error(CANCELLED);
    job = c.submit(endpoint, data);
    for await (const msg of job) {
      if (msg.type === "data") return msg.data as unknown[];
      if (msg.type !== "status") continue;
      if (msg.stage === "error") throw new Error(cancelled ? CANCELLED : errorText(msg.message));
      const p = msg.progress_data?.[0];
      if (p) onProgress?.({ message: p.desc ?? "", fraction: p.progress });
      else if (msg.stage === "pending" && msg.position)
        onProgress?.({ message: `Waiting for the app (${msg.position} ahead)`, fraction: null });
    }
    throw new Error(cancelled ? CANCELLED : "The app stopped answering.");
  })();
  return {
    result,
    // Gradio can't stop a running handler, so the server is told first (cancel_run): the cut stops at its next
    // step and isn't saved. Then the client stops listening.
    cancel: async () => {
      cancelled = true;
      if (job) await call("/cancel_run").catch(() => {});
      await job?.cancel();
    },
  };
}

async function call<T>(endpoint: string, args: unknown[] = []): Promise<T> {
  return (await run(endpoint, args).result)[0] as T;
}

// ---- My montages ----

export const appInfo = () => call<Info>("/app_info");
export const listMontages = () => call<Tile[]>("/list_montages");
export const renameMontage = (id: string, title: string) => call<Tile[]>("/rename_montage", [id, title]);
export const deleteMontage = (id: string) => call<Tile[]>("/delete_montage", [id]);

// ---- uploads: each file goes up once, in small batches so the card can count them ----

export type ServerFile = { path: string; url?: string; orig_name?: string; meta: { _type: string } };
export type Media = { files: File[]; album: string };
// a song is an upload, a file the server made (Pick a song for me), or a demo song by name
export type Song = { file: File | ServerFile | null; choice: string };
export type Advanced = { targetLength: number; excerptStart: string; thumbs: boolean; seed: number };
export const NO_ADVANCED: Advanced = { targetLength: 0, excerptStart: "", thumbs: false, seed: 0 };

const uploaded = new WeakMap<File, FileData>();
const BATCH = 4;

async function uploadAll(c: Client, files: File[], isCancelled: () => boolean, onProgress?: (p: Progress) => void) {
  const todo = files.filter((f) => !uploaded.has(f));
  for (let i = 0; i < todo.length; i += BATCH) {
    if (isCancelled()) throw new Error(CANCELLED);
    onProgress?.({ message: `Uploading ${i + 1} of ${todo.length} files`, fraction: i / todo.length });
    const batch = todo.slice(i, i + BATCH);
    const done = await c.upload(await prepare_files(batch), c.config!.root).catch(() => {
      throw new Error(`Couldn't upload ${batch[0].name}${batch.length > 1 ? " and the files with it" : ""}. ` +
        "Check the connection and try again.");
    });
    done?.forEach((fd, k) => fd && uploaded.set(batch[k], fd));
  }
  return files.map((f) => uploaded.get(f)!);
}

async function mediaArgs(c: Client, media: Media, isCancelled: () => boolean, onProgress?: (p: Progress) => void) {
  return media.album ? [null, media.album] : [await uploadAll(c, media.files, isCancelled, onProgress), ""];
}

async function songArg(c: Client, song: Song, isCancelled: () => boolean) {
  return song.file instanceof File ? (await uploadAll(c, [song.file], isCancelled))[0] : song.file;
}

// ---- making and revising a cut ----

// The montage this tab's session holds: Recut and Export work on it. The editor reopens its montage when the
// session has moved on (another montage was made or opened in this tab).
let held = "";
export const holds = (id: string) => held === id;

/** A call that ends in a cut: its JSON is the last output, or before open/regenerate's `extras` (song, brief, title). */
function cutJob(endpoint: string, args: Args, onProgress: (p: Progress) => void, extras = 0): Job<Cut> {
  const job = run(endpoint, args, onProgress);
  return {
    ...job,
    result: job.result.then((d) => {
      const cut = d[d.length - 1 - extras] as Cut;
      held = cut.montage_id;
      return cut;
    }),
  };
}

export const generate = (media: Media, song: Song, brief: string, adv: Advanced, onProgress: (p: Progress) => void) =>
  cutJob("/generate", async (c, isCancelled) => [
    ...(await mediaArgs(c, media, isCancelled, onProgress)), await songArg(c, song, isCancelled), song.choice,
    brief, adv.seed, adv.targetLength, adv.excerptStart, adv.thumbs, "full"], onProgress);

export const openMontage = (id: string, onProgress: (p: Progress) => void) =>
  cutJob("/open_montage", [id], onProgress, 3);

export const recut = (note: string, pins: string[], excluded: string[], onProgress: (p: Progress) => void) =>
  cutJob("/recut_with", [note, pins, excluded], onProgress);

export const regenerate = (id: string, song: Song, brief: string, onProgress: (p: Progress) => void) =>
  cutJob("/regenerate", async (c, isCancelled) => [id, await songArg(c, song, isCancelled), song.choice, brief],
    onProgress, 3);

/** Render the 1080p file; resolves with its download URL. */
export function exportVideo(onProgress: (p: Progress) => void): Job<{ url: string; name: string }> {
  const job = run("/export", [], onProgress);
  return {
    ...job,
    result: job.result.then((d) => {
      // on_export returns gr.update(value=<file>, visible=True), which arrives as {value, visible, __type__}
      const f = (d[0] as { value: { url: string; orig_name?: string } }).value;
      return { url: f.url, name: f.orig_name || "montage.mp4" };
    }),
  };
}

// ---- Pick a song for me (Spotify; the token stays in the server session, never in the browser) ----

/** The Spotify sign-in URL; the page then goes there and comes back with ?spotify_code=&state= (redirect flow). */
export async function spotifyConnect(pageUrl: string): Promise<string> {
  return call<string>("/on_sp_connect", [pageUrl]);
}

/** Finish the sign-in with the code Spotify sent back; resolves with the status line. */
export async function spotifyFinish(code: string, state: string): Promise<string> {
  const d = await run("/on_sp_paste", [`${code} ${state}`]).result;
  return String(d[d.length - 1] ?? "");
}

export type Suggestions = { choices: [string, string][]; value: string | null; note: string };
/** whose photos the songs should fit: media in the create card, or a saved montage's own (by id) */
export type SongFor = { media: Media } | { montageId: string };

export function suggestSongs(songFor: SongFor, mode: string, history: File[], youtube: boolean,
                             onProgress: (p: Progress) => void): Job<Suggestions> {
  const job = run("media" in songFor ? "/on_sp_suggest" : "/sp_suggest_montage", async (c, isCancelled) => [
    ...("media" in songFor ? await mediaArgs(c, songFor.media, isCancelled, onProgress) : [songFor.montageId]),
    history.length ? await uploadAll(c, history, isCancelled) : null, mode, youtube], onProgress);
  return {
    ...job,
    result: job.result.then((d) => {
      const radio = d[0] as { choices?: [string, string][]; value?: string | null };
      return { choices: radio.choices ?? [], value: radio.value ?? null, note: String(d[d.length - 1] ?? "") };
    }),
  };
}

/** Use a suggested song: with the YouTube opt-in the server fetches it and hands back the file; otherwise only a note
 *  on how to get it (file is null). */
export function useSuggestedSong(choice: string, youtube: boolean, onProgress: (p: Progress) => void):
    Job<{ file: ServerFile | null; note: string }> {
  const job = run("/on_sp_use", [choice, youtube], onProgress);
  return {
    ...job,
    result: job.result.then((d) => {
      const f = d[0] as ServerFile | { __type__: string } | null;
      return { file: f && "path" in f ? f : null, note: String(d[2] ?? "") };
    }),
  };
}
