import { type DragEvent, useId, useState } from "react";
import { bytes, plural } from "../format";

/** A dashed drop zone that also opens the file picker (the camera roll on a phone). */
export function DropZone({ label, prompt, accept, multiple, files, onFiles, disabled }: {
  label: string;
  prompt: string;
  accept: string;
  multiple?: boolean;
  files: File[];
  onFiles: (files: File[]) => void;
  disabled?: boolean;
}) {
  const id = useId();
  const [over, setOver] = useState(false);
  const ok = (f: File) => accept.split(",").some((a) => (a.endsWith("/*") ? f.type.startsWith(a.slice(0, -1)) : f.name.toLowerCase().endsWith(a)));
  function drop(e: DragEvent) {
    e.preventDefault();
    setOver(false);
    if (disabled) return;
    const dropped = [...e.dataTransfer.files].filter(ok);
    if (dropped.length) onFiles(multiple ? [...files, ...dropped] : dropped.slice(0, 1));
  }
  const size = files.reduce((n, f) => n + f.size, 0);
  return (
    <div className="dropzone-wrap">
      <label htmlFor={id} className={`dropzone${over ? " is-over" : ""}${files.length ? " has-files" : ""}`}
             onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
             onDrop={drop}>
        <span className="dropzone-label">{label}</span>
        <span className="dropzone-prompt">
          {files.length
            ? multiple ? `${plural(files.length, "file")} · ${bytes(size)}` : files[0].name
            : prompt}
        </span>
        <input id={id} type="file" accept={accept} multiple={multiple} disabled={disabled} className="sr-only"
               onChange={(e) => {
                 const picked = [...(e.target.files ?? [])];
                 if (picked.length) onFiles(multiple ? [...files, ...picked] : picked);
                 e.target.value = "";
               }} />
      </label>
      {files.length > 0 && !disabled && (
        <button type="button" className="btn btn-link btn-sm" onClick={() => onFiles([])}>
          Clear
        </button>
      )}
    </div>
  );
}
