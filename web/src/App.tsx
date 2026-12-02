import { useEffect, useState } from "react";
import { Navigate, Outlet, Route, Routes } from "react-router";
import { appInfo, type Info, signedIn } from "./api";
import { InfoContext } from "./context";
import Create from "./pages/Create";
import Dashboard from "./pages/Dashboard";
import Editor from "./pages/Editor";
import SignIn from "./SignIn";

export default function App() {
  const [state, setState] = useState<"checking" | "out" | "in">("checking");
  const [info, setInfo] = useState<Info | null>(null);
  useEffect(() => {
    signedIn().then((ok) => setState(ok ? "in" : "out"), () => setState("out"));
  }, []);
  useEffect(() => {
    if (state === "in") appInfo().then(setInfo, () => {}); // pages still work without it (no sample links)
  }, [state]);
  if (state === "checking") return null;
  if (state === "out") return <SignIn onDone={() => setState("in")} />;
  return (
    <InfoContext.Provider value={info}>
      <Routes>
        {/* the create card is a dialog over the dashboard, with its own URL so Back closes it */}
        <Route path="/" element={<><Dashboard /><Outlet /></>}>
          <Route path="new" element={<Create />} />
        </Route>
        <Route path="/m/:id" element={<Editor />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </InfoContext.Provider>
  );
}
