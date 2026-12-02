import { useCallback, useEffect, useRef, useState } from "react";
import { CANCELLED, type Job, type Progress } from "../api";

export type Running = Progress & { startedAt: number };

/** Runs one api.ts Job at a time: its progress, Cancel, and a friendly error (a Cancel is not an error). */
export function useJob<T>() {
  const [progress, setProgress] = useState<Running | null>(null);
  const [error, setError] = useState("");
  const job = useRef<Job<T> | null>(null);
  const last = useRef(""); // the last run's error, readable right after start() resolves ("" = done or cancelled)

  const start = useCallback(async (make: (onProgress: (p: Progress) => void) => Job<T>): Promise<T | null> => {
    const startedAt = Date.now();
    setError("");
    last.current = "";
    setProgress({ message: "Starting", fraction: null, startedAt });
    const j = make((p) => setProgress({ ...p, startedAt }));
    job.current = j;
    try {
      return await j.result;
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e);
      if (message !== CANCELLED) setError((last.current = message));
      return null;
    } finally {
      if (job.current === j) {
        job.current = null;
        setProgress(null);
      }
    }
  }, []);

  const cancel = useCallback(() => job.current?.cancel(), []);
  useEffect(() => () => void job.current?.cancel(), []); // leaving the page stops the run

  const lastError = useCallback(() => last.current, []);
  return { running: progress !== null, progress, error, setError, start, cancel, lastError };
}
