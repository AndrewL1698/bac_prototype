import type { ReactNode } from "react";

export type PrintState = "open" | "kept" | "out" | "exported";
const SAID: Record<PrintState, string> = { open: "", kept: "kept", out: "removed", exported: "exported" };

/** The instant print: a 16:9 picture in a white frame whose wide bottom margin carries a state cell and a caption.
 *  Presentational only: wrap it in a link or button to make it act. */
export function Print({ src, state = "open", caption, size = "strip", selected = false, children }: {
  src: string | null;
  state?: PrintState;
  caption: ReactNode;
  size?: "strip" | "tile" | "card";
  selected?: boolean;
  children?: ReactNode; // extra lines on the margin (a tile's rename field)
}) {
  return (
    <figure className={`print print-${size}${selected ? " is-selected" : ""}`} data-state={state}>
      <div className="print-pic">{src && <img src={src} alt="" loading="lazy" draggable={false} />}</div>
      <figcaption>
        <span className="cell" aria-hidden="true" />
        <span className="print-caption">{caption}</span>
        {SAID[state] && <span className="sr-only">, {SAID[state]}</span>}
        {children}
      </figcaption>
    </figure>
  );
}
