import { type FormEvent, useState } from "react";
import { signIn } from "./api";
import { Button, ErrorLine, TextField, Wordmark } from "./components/ui";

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
      setError("Can't reach the app. Is the Colab runtime still running?");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="signin">
      <form onSubmit={submit} className="panel">
        <Wordmark />
        <p className="muted">Sign in with the username and password set for this app.</p>
        <TextField label="Username" name="username" autoComplete="username" defaultValue="montage" required />
        <TextField label="Password" name="password" type="password" autoComplete="current-password" required autoFocus />
        <ErrorLine message={error} />
        <Button type="submit" variant="primary" disabled={busy}>{busy ? "Signing in…" : "Sign in"}</Button>
      </form>
    </main>
  );
}
