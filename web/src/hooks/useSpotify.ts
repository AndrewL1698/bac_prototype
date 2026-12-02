import { useEffect, useState } from "react";
import { spotifyConnect, spotifyFinish } from "../api";

const here = () => location.origin + location.pathname;

/** Spotify sign-in (redirect flow): Connect sends the page to Spotify, which comes back to the same URL with
 *  ?spotify_code=&state=. The code is handed to the server at once and dropped from the address bar (a refresh
 *  would retry a used-up code). The token itself stays in the server session. */
export function useSpotify() {
  const [status, setStatus] = useState("");
  const [connected, setConnected] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function finish(code: string, state: string) {
    setBusy(true);
    setError("");
    try {
      setStatus(await spotifyFinish(code, state));
      setConnected(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    const q = new URLSearchParams(location.search);
    const code = q.get("spotify_code");
    if (!code) return;
    history.replaceState(history.state, "", here());
    void finish(code, q.get("state") ?? "");
  }, []);

  async function connect() {
    setBusy(true);
    setError("");
    try {
      location.href = await spotifyConnect(here());
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  }

  /** The callback page's fallback: it shows "<code> <state>" to paste when it couldn't send the browser back. */
  async function paste(text: string) {
    const [code, state, ...rest] = text.trim().split(/\s+/);
    if (!code || !state || rest.length) setError("Paste the whole code shown on the Spotify page (two parts separated by a space).");
    else await finish(code, state);
  }

  return { status, connected, busy, error, connect, paste };
}

export type Spotify = ReturnType<typeof useSpotify>;
