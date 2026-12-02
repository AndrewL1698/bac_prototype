import { useEffect, useState } from "react";
import { Link, Route, Routes, useParams } from "react-router";
import { signedIn } from "./api";
import SignIn from "./SignIn";

// The three screens arrive in 24.1b PR B (designed with the impeccable skill); these placeholders prove the routes.
function Dashboard() {
  return (
    <main className="page">
      <h1>My montages</h1>
      <Link to="/new">New montage</Link> · <a href="/simple">Simple page</a>
    </main>
  );
}

function Create() {
  return (
    <main className="page">
      <h1>New montage</h1>
      <Link to="/">Back</Link>
    </main>
  );
}

function Editor() {
  const { id } = useParams();
  return (
    <main className="page">
      <h1>Montage {id}</h1>
      <Link to="/">My montages</Link>
    </main>
  );
}

export default function App() {
  const [state, setState] = useState<"checking" | "out" | "in">("checking");
  useEffect(() => {
    signedIn().then((ok) => setState(ok ? "in" : "out"), () => setState("out"));
  }, []);
  if (state === "checking") return null;
  if (state === "out") return <SignIn onDone={() => setState("in")} />;
  return (
    <Routes>
      <Route path="/" element={<Dashboard />} />
      <Route path="/new" element={<Create />} />
      <Route path="/m/:id" element={<Editor />} />
    </Routes>
  );
}
