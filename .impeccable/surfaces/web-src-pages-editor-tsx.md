---
version: 1
slug: "web-src-pages-editor-tsx"
primary_target: "web/src/pages/Editor.tsx"
related_targets: []
---

# Surface: Montage editor (web, `/m/<id>`)

Mode: Operate. World: Print Table, inherited from the Gradio editor workspace (`.impeccable/surfaces/montage-app-gradio-app-py.md`): same thesis, signature prints and readout. Shared vocabulary and rules as in the dashboard brief.

1. **Job and audience:** someone with a first cut who wants it better: watch, keep or remove shots, tell the editor what to change, Recut; switch the song or brief and Regenerate; Export.
2. **Outcome and proof:** each recut visibly answers the notes; every shot says why it is there; the 1080p file downloads.
3. **Selected direction:** top bar: "← My montages", the title (rename in place), Export 1080p (secondary) right. Three columns 3 : 6 : 3: Song and brief panel (Now: song name; Upload song / Demo song and drop zone; Pick a song for me; the brief, prefilled; Regenerate), the monitor with the readout strip attached (tempo the one lit figure; settle motion when a cut lands), the Director panel (editor's note, warnings, notes history, The plan collapsed). Below, full width, the Revise panel: the row of shot prints (selected ring, state cell, removed = struck and greyed), then the dock: Selected shot (print card, "0:12 a003 · photo", Why, Keep / Remove), Note for the editor, Changes (Recut · n changes, the list, Removed earlier, Put back removed shots).
4. **Scope and boundaries:** no adding media here (start a new montage); no timeline editing, transitions or effects. One red button: Recut; once the song or brief differs from the cut's, Regenerate turns red and Recut grey, and if Keep/Remove changes are pending a muted line under Regenerate says they won't carry over (Andrew, 2026-12-02).
5. **States and ranges:** 10-40 shots; notes history 0-20. Arriving from the card: the cut is in hand, instant. Arriving from the dashboard or a link: the editor shows at once with the cover on the monitor, title and song filled from the tile, and the stage text and bar on the monitor while `open_montage` runs (seconds normally, about 3 minutes after a runtime restart; Andrew, 2026-12-02); Revise, Recut, Regenerate and Export wait. Recut, Regenerate and Export: progress on the monitor, the last video stays dimmed under it, actions disabled; Cancel for Recut and Regenerate. If this tab's session moved to another montage, Recut and Export reopen it first. Errors: red-wash line under the readout with the server's message; a deleted montage returns to the dashboard with that message.
6. **Interaction and layout:** Keep/Remove live in the browser (pins, excluded) and go with Recut (`recut_with`); the Changes list is the difference to the last cut. Click or Enter on a print selects it; arrow keys move along the row. Phone (390 px): one column: top bar, monitor, readout as a 2 x 2 grid, Revise (print row scrolls sideways, dock stacked), Director, Song and brief.
7. **Constraints and open decisions:** endpoints `open_montage`, `recut_with`, `regenerate`, `export`, `rename_montage`, `cancel_run`, song-pick as in the card. Videos and thumbnails only through `fileUrl()`.
