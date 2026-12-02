import { useEffect, useState } from "react";
import { mmss } from "../format";
import type { Running } from "../hooks/useJob";
import { Button } from "./ui";

/** A wait made visible: the stage the server reports, how far along, how long so far, and (optionally) Cancel. */
export function Progress({ progress, onCancel }: { progress: Running; onCancel?: () => void }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);
  const pct = progress.fraction === null ? null : Math.round(Math.min(1, Math.max(0, progress.fraction)) * 100);
  return (
    <div className="progress" role="status" aria-live="polite">
      <div className="progress-line">
        <span className="progress-stage">{progress.message || "Working"}</span>
        <span className="progress-time">{mmss((now - progress.startedAt) / 1000)}</span>
      </div>
      <div className={`progress-track${pct === null ? " is-indeterminate" : ""}`} role="progressbar"
           aria-label={progress.message || "Working"} aria-valuemin={0} aria-valuemax={100}
           aria-valuenow={pct ?? undefined}>
        <div className="progress-fill" style={pct === null ? undefined : { width: `${pct}%` }} />
      </div>
      {onCancel && <Button size="sm" onClick={onCancel}>Cancel</Button>}
    </div>
  );
}
