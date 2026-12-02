import { Fragment, type ReactNode } from "react";

// The few Markdown bits the server writes (plan, song-pick notes): **bold**, `code`, [links](https://...), "- " lists.
// Built as React nodes, never as HTML, so server text can't inject markup.
function inline(text: string): ReactNode[] {
  const out: ReactNode[] = [];
  const re = /\*\*(.+?)\*\*|`(.+?)`|\[(.+?)\]\((https?:\/\/[^\s)]+)\)/g;
  let last = 0;
  for (const m of text.matchAll(re)) {
    out.push(text.slice(last, m.index));
    if (m[1]) out.push(<strong key={m.index}>{m[1]}</strong>);
    else if (m[2]) out.push(<code key={m.index}>{m[2]}</code>);
    else out.push(<a key={m.index} href={m[4]} target="_blank" rel="noreferrer">{m[3]}</a>);
    last = m.index! + m[0].length;
  }
  out.push(text.slice(last));
  return out;
}

export function Markdown({ text, className }: { text: string; className?: string }) {
  const blocks = text.trim().split(/\n\s*\n/).filter(Boolean);
  return (
    <div className={className ? `md ${className}` : "md"}>
      {blocks.map((b, i) => {
        const lines = b.split("\n");
        if (lines.every((l) => /^\s*[-*] /.test(l)))
          return <ul key={i}>{lines.map((l, k) => <li key={k}>{inline(l.replace(/^\s*[-*] /, ""))}</li>)}</ul>;
        if (lines.every((l) => l.startsWith("> ")))
          return <p key={i} className="md-note">{inline(lines.map((l) => l.slice(2)).join(" "))}</p>;
        return <p key={i}>{lines.map((l, k) => <Fragment key={k}>{k > 0 && <br />}{inline(l.replace(/ {2}$/, ""))}</Fragment>)}</p>;
      })}
    </div>
  );
}
