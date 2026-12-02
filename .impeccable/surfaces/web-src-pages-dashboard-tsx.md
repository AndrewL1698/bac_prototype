---
version: 1
slug: "web-src-pages-dashboard-tsx"
primary_target: "web/src/pages/Dashboard.tsx"
related_targets: []
---

# Surface: My montages dashboard (web, `/`)

Mode: Operate. World: Print Table (DESIGN.md), inherited unchanged; a new surface in an established world, structure fixed by spec 24 section 6.2 (no concept round). Shared with the create card and editor: one component vocabulary (Print, Panel, Button, Field, DropZone, Progress, SourceToggle), labels as on today's Gradio page, one red button on screen at a time, phone-complete at 390 px.

1. **Job and audience:** someone with a camera roll who made montages here before (or is about to make the first), on a laptop or phone, sometimes in front of a demo audience. They want to find a montage, watch or download it, or start a new one.
2. **Outcome and proof:** one click opens a montage in the editor; "+ New montage" is the obvious next action. Real content only: covers are each montage's first shot, titles default to "<song> · <Mon day>".
3. **Selected direction:** the dashboard is your pile of finished prints (chosen by Andrew, 2026-12-02). Each montage is a large white instant print on the black table: the cover in the frame, the title written on the wide bottom margin in print ink with the state cell before it (filled print-ink square = Exported, hollow = not yet). Under the print, on the table, muted and tabular: song · length · date (viewer's local time, "Dec 1"), and a quiet action row: Rename · Download (only when exported) · Delete. Top bar: wordmark + tagline left, "+ New montage" right, the one red button.
4. **Scope and boundaries:** routes `/` and the modal `/new` over it. No search, sorting, folders or sharing. No hover-only actions (touch). Nothing red except "+ New montage", focus rings, and Delete's confirm button.
5. **States and ranges:** 0 to about 50 montages; titles up to 80 chars (two lines on the margin, then ellipsis); a missing cover shows the monitor-well grey inside the print. Loading: blank print frames (skeleton, no spinner). Empty: one large empty print with a dashed frame holding the "+ New montage" button and the line "Your montages appear here as prints after you Generate." Locked share link (no APP_PASSWORD): the server's message in place of the grid; New montage still works. Can't reach the app: a red-wash line with Try again. Delete: inline confirm in the tile ("Delete "<title>"? Its cuts and uploads go too." Delete / Keep).
6. **Interaction and layout:** responsive grid of prints (about 240 px wide on desktop, two columns at 390 px). The whole print opens `/m/<id>` (a real link: open in a new tab works). Rename swaps the title for an input in place (Enter saves, Esc cancels, empty refused with the server's message). Download is a plain link to the export. After a delete the grid reflows.
7. **Constraints and open decisions:** data from `list_montages` (tile JSON); file URLs via `fileUrl()`. No new endpoint. Builder must not invent counts, badges or stats.
