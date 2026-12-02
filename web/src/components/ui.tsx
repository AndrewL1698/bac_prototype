import type { ComponentProps, InputHTMLAttributes, ReactNode, TextareaHTMLAttributes } from "react";
import { useId } from "react";

type ButtonProps = ComponentProps<"button"> & { // incl. ref (React 19)
  variant?: "primary" | "secondary" | "link";
  size?: "md" | "sm";
};

/** One primary (red) button on screen at a time; everything else is secondary or a link. */
export function Button({ variant = "secondary", size = "md", className = "", type = "button", ...rest }: ButtonProps) {
  return <button type={type} className={`btn btn-${variant} btn-${size} ${className}`} {...rest} />;
}

export function Wordmark() {
  return (
    <div className="wordmark">
      <span className="wordmark-name">Montage</span>
      <span className="wordmark-tag">You direct, the music sets the timing, the system does the rest.</span>
    </div>
  );
}

export function TopBar({ children }: { children: ReactNode }) {
  return <header className="topbar">{children}</header>;
}

/** A workspace panel: one frame; what's inside sits flat. */
export function Panel({ title, hint, className = "", children }: {
  title: string; hint?: string; className?: string; children: ReactNode;
}) {
  return (
    <section className={`panel ${className}`} aria-label={title}>
      <h2 className="panel-title">{title}{hint && <span className="hint">{hint}</span>}</h2>
      {children}
    </section>
  );
}

/** A numbered step title, as on the Gradio page ("1 Add photos and videos"). */
export function Step({ n, children }: { n: number; children: ReactNode }) {
  return <h3 className="step"><span className="step-num" aria-hidden="true">{n}</span>{children}</h3>;
}

type FieldProps = { label: string; hint?: string; hideLabel?: boolean };

export function TextField({ label, hint, hideLabel, ...rest }: FieldProps & InputHTMLAttributes<HTMLInputElement>) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id} className={hideLabel ? "sr-only" : undefined}>{label}</label>
      <input id={id} {...rest} />
      {hint && <p className="field-hint">{hint}</p>}
    </div>
  );
}

export function TextArea({ label, hint, hideLabel, ...rest }: FieldProps & TextareaHTMLAttributes<HTMLTextAreaElement>) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id} className={hideLabel ? "sr-only" : undefined}>{label}</label>
      <textarea id={id} {...rest} />
      {hint && <p className="field-hint">{hint}</p>}
    </div>
  );
}

export function Checkbox({ label, checked, onChange, disabled }: {
  label: string; checked: boolean; onChange: (v: boolean) => void; disabled?: boolean;
}) {
  return (
    <label className="checkbox">
      <input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <span>{label}</span>
    </label>
  );
}

/** Radio pills for a source choice (Upload media / Demo album). */
export function SourceToggle<T extends string>({ label, options, value, onChange, disabled }: {
  label: string; options: { value: T; label: string }[]; value: T; onChange: (v: T) => void; disabled?: boolean;
}) {
  const name = useId();
  return (
    <div className="toggle" role="radiogroup" aria-label={label}>
      {options.map((o) => (
        <label key={o.value} className={`pill${o.value === value ? " is-on" : ""}`}>
          <input type="radio" name={name} value={o.value} checked={o.value === value} disabled={disabled}
                 onChange={() => onChange(o.value)} />
          <span>{o.label}</span>
        </label>
      ))}
    </div>
  );
}

export function Select({ label, options, value, onChange, disabled }: {
  label: string; options: { value: string; label: string }[]; value: string; onChange: (v: string) => void;
  disabled?: boolean;
}) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <select id={id} value={value} disabled={disabled} onChange={(e) => onChange(e.target.value)}>
        {options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
      </select>
    </div>
  );
}

/** Native disclosure with the drawn chevron (DESIGN.md Accordion). */
export function Disclosure({ summary, open, children }: { summary: string; open?: boolean; children: ReactNode }) {
  return (
    <details className="disclosure" open={open}>
      <summary><span className="chevron" aria-hidden="true" />{summary}</summary>
      <div className="disclosure-body">{children}</div>
    </details>
  );
}

/** The error panel: red wash, red frame, text-colour copy, the server's own words. */
export function ErrorLine({ message, onRetry }: { message: string; onRetry?: () => void }) {
  if (!message) return null;
  return (
    <div className="error" role="alert">
      <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
        <circle cx="8" cy="8" r="6.75" fill="none" stroke="currentColor" strokeWidth="1.5" />
        <path d="M8 4.5v4.25M8 10.75v.75" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
      </svg>
      <p>{message}</p>
      {onRetry && <Button size="sm" onClick={onRetry}>Try again</Button>}
    </div>
  );
}
