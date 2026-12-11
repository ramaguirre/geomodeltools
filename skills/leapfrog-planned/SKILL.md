---
name: leapfrog-planned
description: Convert a table of proposed / planned / recommended drillholes (any layout, any sender, CSV/Excel, Spanish or English headers) into a Leapfrog Geo planned-drillhole CSV with geomodeltools. Use when the user says "convert to Leapfrog planned", "planned format", "LFGEO", "tabla de recomendaciones a Leapfrog", "importar sondajes planificados", or gives a drill plan and wants it in Leapfrog.
---

# Leapfrog planned drillholes

The writer is `geomodeltools.planned` (command `geomodeltools-planned`, in the geomodeltools venv). It never guesses columns:
**you** work out the mapping for each file, show it, then run it. Layouts vary by sender, so there are no templates.

Python: `C:\Users\amsraguirre\.venvs\geomodeltools\Scripts\python.exe` (or the `geomodeltools-planned.exe` beside it).

## 1. Inspect

```
geomodeltools-planned "<file>" --inspect
```

Prints how the file was read (delimiter, decimal, encoding), every column with sample values, and a suggested mapping (exact
Leapfrog names, then `guess_table`'s roles). The suggestion is a hint, not the answer. Also look at the raw file (`head`, the
far-right columns, the last rows): the inspect view can hide what matters.

## 2. Work out the mapping

Fields: `hole x y z azimuth dip target` (required) and `lift drift distance extension` (optional; blanks become 0/0/10/0).

- `target` is the hole's planned **length** (Largo, Profundidad, Target Depth, EOH, Length). Not "Distance" (Leapfrog's lift/drift
  onset), not a sequence number, not an end-of-hole elevation.
- `dip`: inclination from horizontal, either sign (the writer makes it positive down). A column of values near 0 or 180 is a
  plunge from vertical or a bearing, not a dip: stop and ask.
- If the plan gives end-of-hole X/Y/Z instead of azimuth/dip/length, stop: the writer does not compute that yet; say so.
- Check the read: a file whose numbers use thousands separators ("7,459,687") or a wrong decimal guess shows up as odd sample
  values. If a geometry column looks wrong, re-read with `read_table(path, {"decimal": ".", "delimiter": ";"})` in Python.

**Comment** gets every other non-empty cell (that is the user's rule). Exclude only what is clearly not about that row:
a second table pasted beside the main one (unnamed columns holding other holes' names and coordinates), totals rows, and
sheet scratch. Name what you exclude and why. Columns with no header are called `col<N>` (N from 1).

Show the mapping as a short table (Leapfrog field ← source column, with one sample value) plus the excludes. If every
required field maps cleanly, proceed; if any choice is a judgement call (two candidate length columns, unclear dip
convention), ask first.

## 3. Write

```
geomodeltools-planned "<file>" --map hole=<col> x=<col> y=<col> z=<col> azimuth=<col> dip=<col> target=<col> [lift=..] \
    --exclude "<col>" ... -o "<out>"
```

Columns already named as Leapfrog names them need no `--map`. In Python: `write_leapfrog_planned(df, mapping, out, exclude=[...])`.

**Where the output goes:** follow the project's own rules (a `LEEME.md` / `README.md` in the data folder, the `project-layout`
skill). Input folders are usually read-only for tools: do not write next to a sender's file. Name it
`<YYYYMMDD of the source>_<short description>_planned_format_LFGEO.csv`. Never overwrite an existing file without asking.

## 4. Report

From the printed report, tell the user in plain words:

- how many holes were written, and every row left out with its reason;
- dips made positive (and whether the file mixed signs: a data-entry problem worth telling the sender);
- which holes got default lift/drift/distance/extension;
- the collar notes (same position, different elevation), and anything else odd you saw: round placeholder elevations
  (1600.0), statuses like "no liberada", duplicated holes, columns excluded from Comment;
- the output path, in full.

Import in Leapfrog Geo: **Drillholes → Planned Drillholes → Import** (Comment can be mapped or ignored).
