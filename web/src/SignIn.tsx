import { type FormEvent, useState } from "react";
import { signIn } from "./api";

/** The app's password (Colab Secret APP_PASSWORD), checked by Gradio's own /login. */
export default function SignIn({ onDone }: { onDone: () => void }) {
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    setBusy(true);
    setError("");
    try {
      if (await signIn(String(form.get("username")), String(form.get("password")))) onDone();
      else setError("That username and password don't match.");
    } catch {
      setError("Can't reach the app. Is it still running?");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="signin">
      <form onSubmit={submit} className="panel">
        <h1>Montage</h1>
        <p className="muted">Sign in with the username and password set for this app.</p>
        <label>
          Username
          <input name="username" autoComplete="username" defaultValue="montage" required />
        </label>
        <label>
          Password
          <input name="password" type="password" autoComplete="current-password" required autoFocus />
        </label>
        {error && <p role="alert">{error}</p>}
        <button className="primary" disabled={busy}>
          {busy ? "Signing in…" : "Sign in"}
        </button>
      </form>
    </main>
  );
}
