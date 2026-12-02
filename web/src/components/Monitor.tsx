import type { ReactNode } from "react";
import { mmss } from "../format";

/** The program monitor: the darkest surface, so the footage is the brightest thing on screen. While `busy` the last
 *  video stays dimmed under the progress; before there is a video, `poster` (the montage's cover) stands in. */
export function Monitor({ video, poster, busy, children }: {
  video: string | null; poster?: string | null; busy?: ReactNode; children?: ReactNode;
}) {
  return (
    <div className={`monitor${busy ? " is-busy" : ""}`}>
      {video ? (
        <video key={video} src={video} poster={poster ?? undefined} controls playsInline preload="metadata" />
      ) : poster ? (
        <img src={poster} alt="" />
      ) : null}
      {busy && <div className="monitor-busy">{busy}</div>}
      {children}
    </div>
  );
}

/** The readout strip under the monitor. Tempo is the one lit figure; values settle in when a cut lands (`cutKey`). */
export function Readout({ tempo, shots, length, director, cutKey }: {
  tempo?: number; shots?: number; length?: number; director?: string; cutKey?: string;
}) {
  const idle = !cutKey;
  const none = "–"; // until the first cut lands
  return (
    <dl className={`readout${idle ? " is-idle" : ""}`} key={cutKey ?? "idle"}>
      <div><dt>Tempo</dt><dd className="lit">{idle ? none : tempo}<span className="unit">BPM</span></dd></div>
      <div><dt>Shots</dt><dd>{idle ? none : shots}</dd></div>
      <div><dt>Length</dt><dd>{idle || length === undefined ? none : mmss(length)}</dd></div>
      <div><dt>Director</dt><dd className="word">{idle ? none : director}</dd></div>
    </dl>
  );
}
