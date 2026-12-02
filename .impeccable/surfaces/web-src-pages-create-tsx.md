---
version: 1
slug: "web-src-pages-create-tsx"
primary_target: "web/src/pages/Create.tsx"
related_targets: []
---

# Surface: New montage card (web, `/new`)

Mode: Operate. World: Print Table, inherited; it is today's Media panel and Director's brief moved into a card. Shared vocabulary and rules as in the dashboard brief.

1. **Job and audience:** someone with 30-80 photos and clips and one song who wants a first cut. On a phone they pick straight from the camera roll.
2. **Outcome and proof:** Generate as soon as there is media and a song; the editor opens on its own when the cut is done.
3. **Selected direction:** a modal card (native dialog) over the dashboard with its own URL, so Back closes it; full-screen sheet on phones. Top to bottom, labels as today: header "New montage" + close; Connect Spotify (for song suggestions) with "Have Spotify? Connect first: it reloads this page." (until the popup PR); step 1 "Add photos and videos" with Upload media / Demo album, the drop zone (multiple, image/* and video/*) and a one-line count of what's added; step 2 "Pick a song" with Upload song / Demo song and its drop zone or list, then the "Pick a song for me (Spotify)" disclosure (how to pick, Suggest songs, suggestions, Use this song, the YouTube opt-in); "Advanced" collapsed (target length 45-60, excerpt start, let the director see thumbnails, seed); step 3 "Director's brief (optional)" with today's placeholder; Generate (red) at the bottom, disabled with a muted reason until media and a song exist.
4. **Scope and boundaries:** no new options beyond today's page; the lab-only "System" stays in /lab. Never upload before Generate.
5. **States and ranges:** 1-200 files, up to a few GB. Generating: the fields lock and the card shows one progress block in place of the Generate row: "Uploading 38 files" first, then the server's stage text ("finding the beats"), a bar with the fraction, elapsed time, and Cancel (secondary); Esc, the backdrop and Back don't close it meanwhile. Cancel stops the run (nothing saved) and returns the card to editable. Errors (too few files, unreadable song): red-wash panel above Generate with the server's message; fields stay as they were. Sample links only when the server has demo media (`app_info`).
6. **Interaction and layout:** one column, 560 px max on desktop. Source toggles are radio pills. Drop zones accept drag, click and (phone) the camera roll. Done: replace `/new` with `/m/<id>` and hand the cut to the editor (no reopen).
7. **Constraints and open decisions:** endpoints `generate`, `cancel_run`, `on_sp_connect`, `on_sp_paste`, `on_sp_suggest`, `on_sp_use`, `app_info`. The Spotify token stays on the server; nothing goes to browser storage.
