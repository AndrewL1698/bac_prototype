---
name: Montage
description: Print Table. Your shots are white instant prints on a neutral black table; one signal red marks action, selection and what you kept.
colors:
  signal-red: "#d22f22"
  signal-red-hover: "#e5402f"
  signal-red-wash: "rgba(210, 47, 34, 0.16)"
  red-ink: "#ffffff"
  table-black: "#121212"
  panel: "#1a1a1a"
  monitor-well: "#0a0a0a"
  input: "#232323"
  hairline: "#2b2b2b"
  hairline-strong: "#3c3c3c"
  text: "#f2f2f2"
  muted-text: "#9ba1a9"
  placeholder-text: "#8f959e"
  print-white: "#fafafa"
  print-ink: "#121212"
typography:
  headline:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "19px"
    fontWeight: 600
    letterSpacing: "-0.015em"
  page-title:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "15px"
    fontWeight: 600
  readout-figure:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "28px"
    fontWeight: 800
    letterSpacing: "-0.02em"
    fontFeature: "tnum"
  readout-word:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "16px"
    fontWeight: 600
  readout-unit:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "13px"
    fontWeight: 600
  title:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "13px"
    fontWeight: 600
  body:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.5
  body-small:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "13px"
    fontWeight: 400
    lineHeight: 1.5
  readout-label:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "12px"
    fontWeight: 400
  print-caption:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "11px"
    fontWeight: 600
    fontFeature: "tnum"
  tile-caption:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "13px"
    fontWeight: 600
    lineHeight: 1.25
  dock-label:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "11px"
    fontWeight: 500
    letterSpacing: "0.06em"
rounded:
  print: "2px"
  panel: "6px"
  pill: "999px"
spacing:
  inner: "8px"
  panel: "10px"
  readout-x: "16px"
  page-x: "20px"
  dock: "20px"
  readout-gap: "32px"
  dialog: "16px"
  step: "22px"
  tile-gap-x: "24px"
  tile-gap-y: "32px"
components:
  button-primary:
    backgroundColor: "{colors.signal-red}"
    textColor: "{colors.red-ink}"
  button-primary-hover:
    backgroundColor: "{colors.signal-red-hover}"
  button-secondary:
    backgroundColor: "{colors.input}"
    textColor: "{colors.text}"
  button-secondary-hover:
    backgroundColor: "{colors.hairline}"
  button-link:
    textColor: "{colors.muted-text}"
  button-link-hover:
    textColor: "{colors.text}"
  button-disabled:
    backgroundColor: "{colors.input}"
    textColor: "{colors.placeholder-text}"
  input:
    backgroundColor: "{colors.input}"
    textColor: "{colors.text}"
  panel:
    backgroundColor: "{colors.panel}"
    rounded: "{rounded.panel}"
    padding: "10px"
  readout:
    backgroundColor: "{colors.panel}"
    textColor: "{colors.text}"
    typography: "{typography.readout-figure}"
    padding: "11px 16px"
  print:
    backgroundColor: "{colors.print-white}"
    textColor: "{colors.print-ink}"
    typography: "{typography.print-caption}"
    rounded: "{rounded.print}"
    padding: "5px 5px 24px"
    width: "168px"
  monitor:
    backgroundColor: "{colors.monitor-well}"
    rounded: "{rounded.panel}"
  print-tile:
    backgroundColor: "{colors.print-white}"
    textColor: "{colors.print-ink}"
    typography: "{typography.tile-caption}"
    rounded: "{rounded.print}"
    padding: "6px 6px 0"
    width: "100%"
  print-card:
    backgroundColor: "{colors.print-white}"
    textColor: "{colors.print-ink}"
    typography: "{typography.print-caption}"
    rounded: "{rounded.print}"
    padding: "6px 6px 0"
    width: "180px"
  print-ghost:
    backgroundColor: "{colors.input}"
    rounded: "{rounded.print}"
    padding: "6px 6px 40px"
  empty-print:
    textColor: "{colors.muted-text}"
    typography: "{typography.body-small}"
    rounded: "{rounded.print}"
    padding: "24px"
    width: "560px"
  top-bar:
    padding: "14px 20px"
  create-card:
    backgroundColor: "{colors.panel}"
    textColor: "{colors.text}"
    rounded: "{rounded.panel}"
    padding: "16px"
    width: "560px"
  create-card-sheet:
    rounded: "0"
    width: "100%"
    height: "100dvh"
  progress-track:
    backgroundColor: "{colors.hairline-strong}"
    height: "3px"
    rounded: "2px"
  progress-fill:
    backgroundColor: "{colors.signal-red}"
  drop-zone:
    backgroundColor: "{colors.input}"
    textColor: "{colors.text}"
    rounded: "{rounded.panel}"
    padding: "22px 16px"
  pill:
    backgroundColor: "{colors.input}"
    textColor: "{colors.text}"
    rounded: "{rounded.pill}"
    padding: "6px 12px"
  pill-on:
    backgroundColor: "{colors.signal-red-wash}"
---

# Design System: Montage

## Overview

**Creative North Star: "The Print Table"**

Your shots are prints laid out on a dark table: pick one up, keep it or put it aside, and the music decides the order. The table is a neutral black with no warm tint; panels sit one step up on it, divided by 1px neutral hairlines. The footage itself arrives as crisp white instant prints, and the only colour the interface adds is one signal red, spent on action, selection and kept marks.

The world refuses both category defaults: the dark graphite pro editor and the pastel soft-card consumer app. It is dark in every OS colour scheme. Hierarchy comes from scale contrast (large figures, small quiet labels) and from state shown as a mark in a fixed cell, not from fills, glows or badges. Archivo carries everything, with tabular figures wherever a number can change.

Density is a workspace, not a landing page: three panels and a revise dock fit a 1440x900 viewport, and each panel draws exactly one frame so inputs inside it sit flat.

**Key Characteristics:**
- Neutral black table, panels one step up, 1px hairlines; no warm tint.
- White instant prints whose wide bottom margin carries timecode and a state cell.
- One signal red for action, selection and kept; white text on red.
- Archivo only; tabular figures for every number.
- Small radii on panels, near-square print corners, no shadows, no glow, no gradients, no tilt.
- One authored motion: readout values settle in when a cut lands.

## Colors

A neutral grey ladder from monitor black to print white, with a single signal red.

### Primary
- **Signal Red** (signal-red): the filled primary button (Generate before a cut, Recut after), focus outlines, the text caret, the selected-print ring, the kept mark in a print's state cell, list markers in Changes, radio and checkbox selection, error borders, and the one lit readout figure (tempo).
- **Signal Red Lift** (signal-red-hover): hover on the primary button.
- **Red Wash** (signal-red-wash): text selection, selected checkbox-label fill, and the error panel background.
- **Red Ink** (red-ink): white text on any red fill (5.0:1).

### Neutral
- **Table Black** (table-black): the page ground.
- **Panel** (panel): the one step up for workspace panels and the readout strip.
- **Monitor Well** (monitor-well): the 16:9 program monitor, the darkest surface, so footage reads as the brightest thing on screen.
- **Input** (input): text fields, secondary buttons, the upload drop zone, disabled buttons.
- **Hairline** (hairline): panel borders, panel-title and top-bar rules, the dock divider.
- **Hairline Strong** (hairline-strong): input and secondary-button borders, the dashed upload outline, the empty selected-shot frame, scrollbars.
- **Text** (text): primary text.
- **Muted Text** (muted-text): labels, hints, readout labels, idle copy (6.7:1 on panel).
- **Placeholder Text** (placeholder-text): placeholders, disabled text, idle readout figures (5.2:1 on input).
- **Print White** (print-white): the instant-print frame, in the timeline and the selected-shot card.
- **Print Ink** (print-ink): timecode and state-cell strokes written on a print's margin (17.9:1).

### Named Rules
**The One Signal Rule.** Red is reserved for action, selection, kept marks and errors. Nothing decorative is red. A screen with nothing selected and nothing to do carries one red element at most.

**The One Lit Figure Rule.** Exactly one readout value is lit red: tempo, because the music owns timing. Every other figure stays in text colour. Do not light a second figure.

**The Neutral Table Rule.** Greys stay neutral (no warm or cool tint in surfaces). Colour on the table comes from the footage and the one red, never from the chrome.

## Typography

**Display Font:** Archivo (with system-ui, sans-serif)
**Body Font:** Archivo
**Label/Mono Font:** Archivo with tabular figures; there is no monospace face.

**Character:** One grotesque at many weights. Numbers get tabular figures so timecodes and readouts never jitter as they change.

### Hierarchy
- **Headline** (600, 19px, -0.015em): the wordmark only.
- **Page Title** (600, 15px): the one heading of a page: "My montages" on the dashboard, the montage's title in the editor's top bar (one line with an ellipsis; two lines under 480px). The create card's own title is a step larger (600, 16px, -0.01em).
- **Readout Figure** (800, 28px, -0.02em, tabular; 22px under 480px): tempo, shot count, length.
- **Readout Word** (600, 16px): a readout value that is a word rather than a number (the director in use).
- **Readout Unit** (600, 13px, no tracking): a unit set right after its figure on the same baseline, 4px off it, in the figure's colour (BPM after tempo).
- **Title** (600, 13px): panel titles (Media, Director, Revise), with an optional 400-weight muted hint after them.
- **Body** (400, 14px, 1.5): the editor's note and general copy.
- **Body Small** (400, 13px, 1.5): tagline, selected-shot reasoning, Changes list, empty-state copy.
- **Readout Label** (400, 12px, muted): the small word beside each readout figure.
- **Print Caption** (600, 11px, tabular, print ink): timecode and short id on a print's margin, with " · kept" or " · out" appended.
- **Tile Caption** (600, 13px, 1.25, print ink): a montage's title on a dashboard tile's margin, up to two lines, then an ellipsis.
- **Dock Label** (500, 11px, 0.06em, uppercase, muted): column labels inside the Revise dock only (Selected shot, Note for the editor, Changes).

### Named Rules
**The Scale Contrast Rule.** In the readout, figures are large and heavy, labels small and muted, on one baseline. Hierarchy is the size gap, not colour or boxes.

**The Tabular Rule.** Every number that can change (timecode, BPM, counts, length) uses tabular figures.

## Layout

A single page, 20px side padding. A top bar (wordmark and tagline left, Export right) sits over a 1px hairline. Below it, three columns in a 3 : 6 : 3 ratio: the Media panel, the monitor with the readout strip attached beneath it, and the Director panel. Under those, the full-width Revise panel: one horizontal row of prints (168px each, scrolls sideways), a hairline, then the dock with three columns: Selected shot, Note, Changes. The Lab accordion stays collapsed at the bottom.

Spacing is tight and consistent: 10px panel padding, 8px between blocks inside a panel, 20px between dock columns, 32px between readout cells. Under 480px the top bar stacks, the readout becomes a two-column grid, and the brief field grows taller.

The React frontend keeps this page as the editor and adds two screens on the same table. Every screen opens with the same top bar (14px by 20px, hairline under it; 12px by 14px under 480px).

- **My montages** (`/`): the page title, then a grid of tile prints that fill the row at a 220px minimum (24px between columns, 32px between rows), newest first. Under 480px it is always two columns (12px by 24px) on 14px page padding.
- **The create card** (`/new`): a 560px card that opens over My montages at a fixed top (at least 24px, or 8% of the viewport) and grows downward, scrolling inside; the page behind does not scroll. Header, a scrolling body (16px padding, 22px between the numbered steps), and a footer pinned at the bottom. Under 600px it becomes a full-screen sheet.
- **The editor** (`/m/<id>`): the same 3 : 6 : 3 columns, with Song and brief in the left column where Media was (12px gaps, 12px by 20px padding). Under 1100px the monitor and Revise go full width, with Director and Song and brief side by side beneath; under 720px everything is one column (monitor, Revise, Director, Song and brief) and the dock's columns stack, divided by hairlines.

## Elevation & Depth

Flat. There are no shadows anywhere (block and input shadows are explicitly off). Depth comes from tonal steps: monitor well below the table, the table, panels one step up, inputs one more step up, and the white prints as the brightest objects. The selected print lifts 4px and gains a 2px red ring; that is a state, not elevation.

The create card is the one surface that sits over another: My montages stays visible under a 60% black scrim (rgba(0, 0, 0, 0.6)) that also quiets the table's red button, and the card itself is panel grey in a hairline frame, still without a shadow. While the monitor works, the last video dims to 30% and Progress sits on an 88% monitor-black band (rgba(10, 10, 10, 0.88)) across its foot, under one hairline.

### Named Rules
**The Tonal Step Rule.** Separate surfaces with a one-step grey change and a 1px hairline, never with a shadow or glow.

## Shapes

Small radii on panels and the monitor (6px), near-square corners on prints (2px), and none on the image inside a print. The monitor and readout share one silhouette: the monitor rounds its top corners, the readout its bottom ones, with a 1px overlap so they read as one object. Borders are always 1px solid hairlines, except the upload drop zone, which is dashed. Drawn marks (the state cell, the accordion chevron) are built from 1.5px strokes.

The React build adds three forms. Radio pills are fully round (pill radius), the only round controls. Dashes mark a frame that is waiting to be filled: the drop zone (6px), the empty selected-shot frame (6px) and the dashboard's empty print (2px); a dashed frame turns solid only while a file is dragged over it. Drawn icons (the back chevron, the close cross, the error ring) are inline 1.5px round-capped strokes in the current text colour.

## Components

### Buttons
- **Shape:** small radius from the theme's small radius scale.
- **Primary:** signal red with white text; hover lifts to signal red lift. Only one primary is visible at a time: Generate before a cut exists, Recut after (Generate drops to secondary). Recut carries the pending count ("Recut · 2 changes").
- **Secondary:** input grey, text colour, strong hairline border; hover goes to hairline grey. Used for Export, Keep/Remove, Put back removed shots.
- **Disabled:** input grey, placeholder text, hairline border, full opacity, not-allowed cursor. Keep/Remove and Recut stay disabled until there is something to act on.
- **Link:** muted text with a strong-hairline underline (3px offset), no fill; hover goes to text colour and underlines in it. The quiet actions: a tile's Rename, Download and Delete, the editor's Rename, Save and Cancel, a drop zone's Clear.
- **Sizes:** 14px semibold, 10px by 16px, 38px tall, 4px radius; small is 13px, 7px by 12px, 32px tall. Background and border ease over 0.15s.
- **Focus:** 2px signal red outline, 2px offset, on buttons, radios and fields.

**The One Red Button Rule.** Each screen shows one filled red button, and it belongs to the next decision. My montages: New montage in the top bar, which turns secondary when the empty print holds its own New montage or while a tile asks to confirm Delete (then the small Delete is the red one, beside a secondary Keep). The create card: Generate, alone in the footer; disabled (grey) with a muted reason beside it until there are media and a song, and replaced by Progress while it runs. The editor: Recut; once the song or brief differs from the cut, Regenerate turns red and Recut grey. Export is always secondary.

### Inputs / Fields
- **Style:** input grey fill, 1px strong hairline, no shadow, red caret.
- **Focus:** border turns signal red.
- **Upload:** the drop zone is a dashed strong-hairline frame on input grey.
- **Choice toggles:** source choices (Upload / Demo) are radio pills; selected gets a red wash, red border and red dot. In the React build a pill is fully round, 13px, 6px by 12px, 6px apart; the native radio is hidden and the dot is drawn (8px, a 1.5px muted ring when off, filled red when on).
- **Drop zone:** a label that is the whole target: a 13px semibold name over a muted prompt, centred, 22px by 16px, 6px radius. Hover or a drag over it brightens the dash to muted grey; a drag turns it solid. Once files are in, the prompt turns text colour and counts them ("3 files · 12 MB", or the one file's name), with a Clear link under the zone.
- **Numbered step:** a 20px hollow circle (strong hairline, muted 11px figure) before a 13px semibold step title (1 Add photos and videos, 2 Pick a song, 3 Director's brief).

### Cards / Containers (workspace panel)
- **Corner Style:** 6px.
- **Background:** panel grey with a 1px hairline frame; blocks inside are transparent and borderless, so each input keeps a single frame.
- **Title:** 13px semibold over a hairline rule, optional muted hint inline.
- **Internal Padding:** 10px, 8px gaps.

### Readout Strip (signature)
Attached under the monitor: label and figure pairs on one baseline. Idle (before any cut) every figure is placeholder grey; once a cut lands, values settle in with the one authored motion (0.45s, opacity 0.25 to 1 and 3px rise, cubic-bezier(.16, 1, .3, 1)), disabled under reduced motion. Tempo is the one lit figure.

### Instant Print (signature)
The timeline is a row of white prints. Each print is a 16:9 image inside a print-white frame with a 5px border and a 24px bottom margin. The margin holds a fixed 9px state cell and the timecode caption in print ink:
- **Open:** hollow square, 1.5px print-ink stroke.
- **Kept:** square filled signal red.
- **Removed:** square struck with a diagonal; the image goes grayscale at 60% opacity.
- **Selected:** 2px signal red ring and a 4px lift.

The state is keyed off the caption suffix (" · kept" / " · out"), so the app writes state as words and the theme draws the mark. The selected-shot card in the dock repeats the print form (6px frame, 22px bottom margin, max 180px); with nothing selected it is an empty strong-hairline frame.

Prints come in three sizes. The strip print (168px) is the timeline above. The card print (180px; 140px under 720px) is the selected-shot card, 6px frame. The tile print is a dashboard tile: it fills its grid cell, 6px frame, and its margin is always two caption lines tall (the 13px tile caption, 8px padding), so the rows beneath every tile line up across the grid; the state cell sits on the first line.
- **Exported:** on a tile, the cell is filled print ink. Not exported stays hollow. Red stays for kept.
- **Removed (React):** the print drops to 60% opacity (back to full while selected), the picture goes greyscale, and a strike crosses the picture corner to corner: a 2px print-white rule over a 2px print-ink rule, so it reads on any shot.
- **Hover:** a strip print that is not selected rises 2px; tile links and strip buttons keep the print's 2px corners for their focus ring.

### Montage Tile
A tile print that opens the montage (a real link). Under it, on the table: a muted 13px meta line (song · length · date, plus " · Exported"), then a row of link buttons (Rename, Download only once exported, Delete) 16px apart. Rename writes on the margin: the title becomes a print-white field with print-ink text and a print-ink frame (red on focus); Enter saves, Esc cancels. Delete swaps the meta and link rows for a confirm line and small Delete (red) and Keep buttons. While the list loads, four blank prints (input grey frame, panel grey picture, no spinner) hold the grid.

### Create Card (dialog)
A native modal dialog: 560px wide, panel grey, hairline frame, 6px radius. Its header is the 16px title and a 32px drawn close button (muted cross; input grey behind it on hover). The body is the numbered steps with Advanced as a collapsed disclosure. The footer, over a hairline, holds the one action: a muted reason on the left and Generate on the right, or, while it runs, Progress in its place and any error above. While Generate runs the card cannot be dismissed: the close button is disabled, Esc, the backdrop and Back do nothing, every field is disabled, and Cancel in Progress is the way out. Under 600px it is a full-screen sheet with no frame or radius, and the footer's button runs full width.

### Progress
The wait made visible: the stage the server reports (first letter capitalised) on the left and the elapsed time (m:ss, muted, tabular) on the right in 13px, a 3px strong-hairline track with a red fill (the width eases over 0.4s; with no fraction a 30% fill slides across every 1.4s), and a small secondary Cancel when the job can stop. It lives in the create card's footer and on the monitor's foot.

### Editor Top Bar
Left: a back link (drawn chevron and "My montages", muted, text colour on hover; a hairline after it), the montage's title as the page title, and a Rename link. Rename turns the title into a text field with a small Save and a Cancel link in place (Esc cancels). Right: Export 1080p, secondary. Under 480px the back link keeps only its chevron, the title may take two lines, and Export drops to the small size.

### Song and Brief Panel
The editor's left panel: a muted "Now:" line with the current song in text colour, the song picker (pills, drop zone or list), the director's brief, then Regenerate stretched full width and a muted line under it saying what Regenerate will do or how to enable it.

### Revise Dock
Three columns under the print row: Selected shot (print card, reasoning, Keep/Remove), Note for the editor, Changes (Recut first, then a red-marked list of pending changes, then Put back removed shots). Changes announces updates politely to assistive tech.

### Accordion
Disclosure uses a drawn chevron (two 1.5px muted strokes) that rotates 90 degrees over 0.2s, not a text triangle.

### Readout (React)
Each figure carries its unit in the readout unit style (BPM after tempo). Before the first cut every value is an en dash in placeholder grey, with no settle; values settle in once a cut lands.

### Empty and Error States
Empty print row: plain muted line "Your shots appear here as prints after you Generate." with no icon. Errors use the red wash fill, red border, text-colour copy and a red icon.

My montages with nothing in it shows one large empty print: a dashed strong-hairline frame (2px radius, up to 560px wide, 16 : 10.5) holding the red New montage button over a muted line, "Your montages appear here as prints after you Generate." The editor's empty selected-shot frame is dashed too, with a muted line inside. An error can carry a small secondary Try again.

## Do's and Don'ts

### Do:
- **Do** keep every surface on the neutral grey ladder (table-black, panel, input) and separate steps with 1px hairlines.
- **Do** show footage as white prints with the timecode and state cell on the bottom margin.
- **Do** show state as a mark in a fixed cell (hollow open, red kept, struck removed), written by the app as a caption suffix.
- **Do** keep exactly one filled red button visible; move primary to the next decision (Generate, then Recut).
- **Do** use tabular figures for every changing number and scale contrast for hierarchy in the readout.
- **Do** keep the app dark regardless of the visitor's OS colour scheme.
- **Do** hand the one red button to the next decision on every screen, and grey the rest (New montage, Generate, Recut or Regenerate, a Delete confirm).
- **Do** keep a dialog's action in its footer and make it impossible to dismiss while its work runs; Cancel is the way out.

### Don't:
- **Don't** use red for decoration, or light a second readout figure.
- **Don't** add shadows, glows or gradients; the removed strike (in the state cell and across a removed picture) is the only drawn diagonal.
- **Don't** tilt prints, add handwriting, or warm-tint the greys.
- **Don't** introduce a second typeface or a monospace face for numbers.
- **Don't** draw a second frame inside a panel; blocks in a panel sit flat.
- **Don't** add transitions or overlays that imply effects between shots; the only authored motion is the readout settle and the chevron turn, and the rest is state feedback (the Progress fill, a print's lift, hover colour).
