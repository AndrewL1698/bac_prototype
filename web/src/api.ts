// Every call the React app makes to the Montage server (montage/app/gradio_app.py), in one place.
// One Client per tab = one Gradio session: the cut that Recut and Export work on lives in it, as on the Gradio page.
import { Client, handle_file } from "@gradio/client";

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

export type Info = { albums: string[]; songs: string[]; spotify: boolean; locked: boolean };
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

/** Run an endpoint, reporting its progress (gr.Progress) and queue position; resolves with its outputs. */
function run(endpoint: string, args: unknown[], onProgress?: (p: Progress) => void): Job<unknown[]> {
  let job: ReturnType<Client["submit"]> | null = null;
  let cancelled = false;
  const result = (async () => {
    const c = await connect();
    if (cancelled) throw new Error(CANCELLED);
    job = c.submit(endpoint, args);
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

// ---- making and revising a cut ----

export type Media = { files: File[]; album: string };
export type Song = { file: File | null; choice: string };

// The montage this tab's session holds: Recut and Export work on it. The editor reopens its montage when the
// session has moved on (another montage was made or opened in this tab).
let held = "";
export const holds = (id: string) => held === id;

/** A call that ends in a cut: its JSON is the last output, or before open/regenerate's `extras` (song, brief, title). */
function cutJob(endpoint: string, args: unknown[], onProgress: (p: Progress) => void, extras = 0): Job<Cut> {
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

const upload = (f: File | null) => f && handle_file(f);

export const generate = (media: Media, song: Song, brief: string, onProgress: (p: Progress) => void) =>
  cutJob("/generate", [media.album ? null : media.files.map(upload), media.album, upload(song.file), song.choice,
    brief, 0, 0, "", false, "full"], onProgress);

export const openMontage = (id: string, onProgress: (p: Progress) => void) =>
  cutJob("/open_montage", [id], onProgress, 3);

export const recut = (note: string, pins: string[], excluded: string[], onProgress: (p: Progress) => void) =>
  cutJob("/recut_with", [note, pins, excluded], onProgress);

export const regenerate = (id: string, song: Song, brief: string, onProgress: (p: Progress) => void) =>
  cutJob("/regenerate", [id, upload(song.file), song.choice, brief], onProgress, 3);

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
