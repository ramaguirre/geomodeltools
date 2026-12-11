"""Leapfrog Geo planned drillholes: write a table of proposed holes as the CSV Leapfrog's *Planned Drillholes > Import* reads.

    df, parse = read_table("plan.csv")
    report = write_leapfrog_planned(df, {"hole": "Pozo", "x": "Este", "y": "Norte", "z": "Cota",
                                         "azimuth": "Az", "dip": "Incl", "target": "Largo"}, "plan_LFGEO.csv")
    print(report)

The writer does not guess which column is which: it is given a ``mapping`` (field -> source column), worked out by a person or an
agent for each file (source layouts vary too much for templates). Keys are the field names in `FIELDS` or the Leapfrog header names
in `HEADER`, any case. A field the mapping leaves out is taken from a column with exactly its Leapfrog name, if there is one.

What is written, in this order: ``Drillhole Name, Easting, Northing, Elevation, Azimuth, Dip, Lift Rate, Drift Rate, Distance,
Extension, Target Depth, Comment``; comma separated, plain ASCII, CRLF line ends.

- Dips are positive downwards (Leapfrog's planned convention): negative dips are made positive, and the report lists them.
- Blank lift rate / drift rate / distance / extension take `DEFAULTS` (0, 0, 10, 0).
- Rows without a name, collar, azimuth, dip or target depth are left out; so are repeated names after the first. The report says why.
- ``Comment`` holds every other non-empty cell of the row as a Python dict, ``{'column': value}``, accents removed; columns with
  no name are called ``col<N>`` (N counted from 1).
- Collars at the same place (within 1 m) with elevations more than 0.5 m apart are noted: usually a typing slip.

Command line: ``geomodeltools-planned plan.csv --inspect`` shows the columns and a suggested mapping;
``geomodeltools-planned plan.csv --map Azimuth=Az Dip=Incl ... -o out.csv`` writes the file.
"""
from __future__ import annotations

import argparse
import csv
import math
import pathlib
import re
import unicodedata
from dataclasses import dataclass, field

import pandas as pd

FIELDS = ("hole", "x", "y", "z", "azimuth", "dip", "lift", "drift", "distance", "extension", "target")
HEADER = {"hole": "Drillhole Name", "x": "Easting", "y": "Northing", "z": "Elevation", "azimuth": "Azimuth", "dip": "Dip",
          "lift": "Lift Rate", "drift": "Drift Rate", "distance": "Distance", "extension": "Extension", "target": "Target Depth"}
REQUIRED = ("hole", "x", "y", "z", "azimuth", "dip", "target")
DEFAULTS = {"lift": 0.0, "drift": 0.0, "distance": 10.0, "extension": 0.0}
#: the roles `guess_table` gives, as planned fields
_GUESS_ROLES = {"hole": "hole", "x": "x", "y": "y", "z": "z", "azimuth": "azimuth", "dip": "dip", "length": "target", "depth": "target"}
_ALIASES = {k.lower(): k for k in FIELDS} | {v.lower(): k for k, v in HEADER.items()}


@dataclass
class PlannedReport:
    """What `write_leapfrog_planned` did: rows written, rows left out (and why), dips flipped, defaults filled, notes."""
    path: pathlib.Path | None = None
    mapping: dict = field(default_factory=dict)
    written: int = 0
    dropped: list = field(default_factory=list)          # (row label, reason)
    dips_flipped: list = field(default_factory=list)     # hole names
    defaults_filled: dict = field(default_factory=dict)  # field -> hole names
    comment_columns: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def __str__(self) -> str:
        lines = [f"{self.written} holes written" + (f" -> {self.path}" if self.path else "")]
        lines.append("mapping: " + ", ".join(f"{HEADER[k]} <- {v!r}" for k, v in self.mapping.items()))
        for label, reason in self.dropped:
            lines.append(f"left out {label}: {reason}")
        if self.dips_flipped:
            lines.append(f"dips made positive ({len(self.dips_flipped)}): {', '.join(self.dips_flipped)}")
        for f, holes in self.defaults_filled.items():
            lines.append(f"{HEADER[f]} blank -> {DEFAULTS[f]:g} ({len(holes)}): {', '.join(holes)}")
        if self.comment_columns:
            lines.append("Comment columns: " + ", ".join(self.comment_columns))
        lines += [f"note: {n}" for n in self.notes]
        return "\n".join(lines)


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().strip()


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and not v.strip()) or v is pd.NA


def _float(v) -> float | None:
    if _blank(v):
        return None
    try:
        x = float(str(v).strip().replace(",", ".")) if isinstance(v, str) else float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def _num(x: float) -> str:
    s = repr(float(x))
    return s[:-2] if s.endswith(".0") else s


def _plain(v):
    """A cell as a plain Python value for the Comment dict: whole floats as ints, text without accents."""
    if isinstance(v, str):
        return _ascii(v)
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, (pd.Timestamp,)):
        return v.isoformat()
    return v


def _comment_name(col: str, columns) -> str:
    """Source column name for the Comment dict: accents removed; pandas' ``Estatus.1`` for a repeated name becomes ``Estatus_2``; a
    column with no name (pandas' ``Unnamed: 23``) becomes ``col24``, its position counted from 1."""
    u = re.fullmatch(r"Unnamed: (\d+)", str(col))
    if u:
        return f"col{int(u.group(1)) + 1}"
    m = re.fullmatch(r"(.+)\.(\d+)", str(col))
    if m and m.group(1) in columns:
        return f"{_ascii(m.group(1))}_{int(m.group(2)) + 1}"
    return _ascii(col)


def resolve_mapping(df: pd.DataFrame, mapping: dict | None = None) -> dict:
    """``mapping`` with its keys made field names, checked against ``df``'s columns, and completed from columns named exactly as
    Leapfrog names a field. Raises ValueError for an unknown field, a missing column, or a required field with no column."""
    out = {}
    for k, col in (mapping or {}).items():
        f = _ALIASES.get(str(k).strip().lower())
        if f is None:
            raise ValueError(f"unknown field {k!r}: use one of {', '.join(FIELDS)} or a Leapfrog name ({', '.join(HEADER.values())})")
        if col not in df.columns:
            raise ValueError(f"{HEADER[f]}: no column {col!r} in the table (columns: {', '.join(map(str, df.columns))})")
        out[f] = col
    by_lower = {str(c).strip().lower(): c for c in df.columns}
    for f in FIELDS:
        if f not in out and HEADER[f].lower() in by_lower:
            out[f] = by_lower[HEADER[f].lower()]
    missing = [HEADER[f] for f in REQUIRED if f not in out]
    if missing:
        raise ValueError(f"no column given for {', '.join(missing)}")
    return {f: out[f] for f in FIELDS if f in out}


def suggest_mapping(df: pd.DataFrame) -> dict:
    """A first suggestion (field -> column): exact Leapfrog names, then `guess_table`'s roles. Only a starting point to review:
    it can mistake a distance or a sequence number for the target depth."""
    by_lower = {str(c).strip().lower(): c for c in df.columns}
    out = {f: by_lower[HEADER[f].lower()] for f in FIELDS if HEADER[f].lower() in by_lower}
    try:
        from .guess import guess_table
        roles = guess_table(df, kind="collars").roles()
    except Exception:  # noqa: BLE001 - a suggestion only
        roles = {}
    for role, col in roles.items():
        f = _GUESS_ROLES.get(role)
        if f and f not in out and col is not None and col not in out.values():
            out[f] = col
    return {f: out[f] for f in FIELDS if f in out}


def planned_table(df: pd.DataFrame, mapping: dict | None = None, *, comment: bool = True,
                  exclude: tuple | list = ()) -> tuple[pd.DataFrame, PlannedReport]:
    """The rows to write (the Leapfrog columns, values as text) and the report. ``exclude`` names source columns kept out of Comment."""
    m = resolve_mapping(df, mapping)
    rep = PlannedReport(mapping={f: str(c) for f, c in m.items()})
    used = set(m.values()) | set(exclude)
    extra = [c for c in df.columns if c not in used and df[c].map(lambda v: not _blank(v)).any()]
    if comment:
        rep.comment_columns = [_comment_name(c, df.columns) for c in extra]
    rows, seen = [], set()
    for i, r in enumerate(df.itertuples(index=False)):
        r = dict(zip(df.columns, r))
        if all(_blank(v) for v in r.values()):
            continue
        name = "" if _blank(r[m["hole"]]) else _ascii(r[m["hole"]])
        label = name or f"row {i + 2}"
        if not name:
            rep.dropped.append((label, "no drillhole name"))
            continue
        vals, bad = {}, []
        for f in ("x", "y", "z", "azimuth", "dip", "target"):
            vals[f] = _float(r[m[f]])
            if vals[f] is None:
                bad.append(HEADER[f])
        if bad:
            rep.dropped.append((label, "no " + ", ".join(bad)))
            continue
        if not 0 <= vals["azimuth"] <= 360:
            rep.dropped.append((label, f"azimuth {vals['azimuth']:g} is outside 0-360"))
            continue
        if abs(vals["dip"]) > 90:
            rep.dropped.append((label, f"dip {vals['dip']:g} is outside -90..90"))
            continue
        if vals["target"] <= 0:
            rep.dropped.append((label, f"target depth {vals['target']:g} is not positive"))
            continue
        if name in seen:
            rep.dropped.append((label, "the name is repeated (the first row with it is kept)"))
            continue
        seen.add(name)
        if vals["dip"] < 0:
            vals["dip"] = -vals["dip"]
            rep.dips_flipped.append(name)
        for f, d in DEFAULTS.items():
            v = _float(r[m[f]]) if f in m else None
            if v is None:
                v = d
                rep.defaults_filled.setdefault(f, []).append(name)
            vals[f] = v
        out = {HEADER["hole"]: name} | {HEADER[f]: _num(vals[f]) for f in FIELDS[1:]}
        if comment:
            meta = {_comment_name(c, df.columns): _plain(r[c]) for c in extra if not _blank(r[c])}
            out["Comment"] = str(meta) if meta else ""
        rows.append(out)
    if rep.dips_flipped and len(rep.dips_flipped) < len(rows):
        rep.notes.append(f"dips had both signs: {len(rep.dips_flipped)} of {len(rows)} were negative and were made positive; "
                         "check those holes really point down")
    rep.notes += _collar_notes(rows)
    rep.written = len(rows)
    cols = list(HEADER.values()) + (["Comment"] if comment else [])
    return pd.DataFrame(rows, columns=cols), rep


def _collar_notes(rows: list, xy_tol: float = 1.0, z_tol: float = 0.5) -> list:
    """Holes whose collars are at the same place but at different elevations."""
    notes, pts = [], [(r[HEADER["hole"]], float(r["Easting"]), float(r["Northing"]), float(r["Elevation"])) for r in rows]
    for i, (a, xa, ya, za) in enumerate(pts):
        for b, xb, yb, zb in pts[i + 1:]:
            if math.hypot(xa - xb, ya - yb) <= xy_tol and abs(za - zb) > z_tol:
                notes.append(f"{a} and {b} share a collar position but their elevations differ ({za:g} vs {zb:g})")
    return notes


def write_leapfrog_planned(df: pd.DataFrame, mapping: dict | None, path, *, comment: bool = True,
                           exclude: tuple | list = ()) -> PlannedReport:
    """Write ``df`` as a Leapfrog planned-drillhole CSV at ``path`` (see the module docstring) and return the `PlannedReport`."""
    table, rep = planned_table(df, mapping, comment=comment, exclude=exclude)
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="ascii", errors="replace", newline="") as f:
        w = csv.writer(f, lineterminator="\r\n")
        w.writerow(table.columns)
        w.writerows(table.itertuples(index=False))
    rep.path = path
    return rep


def _inspect(df: pd.DataFrame, parse) -> str:
    lines = [f"read as: delimiter={parse.delimiter!r} decimal={parse.decimal!r} encoding={parse.encoding!r}, {len(df)} rows", "columns:"]
    for c in df.columns:
        sample = [str(v) for v in df[c].dropna().head(3)]
        lines.append(f"  {str(c)!r}: {', '.join(sample) if sample else '(empty)'}")
    lines.append("suggested mapping (review it):")
    sug = suggest_mapping(df)
    for f in FIELDS:
        lines.append(f"  {HEADER[f]:<15} <- {sug[f]!r}" if f in sug else
                     f"  {HEADER[f]:<15} <- ?" + (f"  (blank: {DEFAULTS[f]:g})" if f in DEFAULTS else "  REQUIRED"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    from .tables import read_table
    p = argparse.ArgumentParser(prog="geomodeltools-planned", description="Write a table of planned holes as a Leapfrog Geo planned-drillhole CSV.")
    p.add_argument("table", type=pathlib.Path, help="input table (any delimiter/encoding, Excel or Parquet)")
    p.add_argument("--map", nargs="+", default=[], metavar="FIELD=COLUMN",
                   help="field (hole, x, y, z, azimuth, dip, lift, drift, distance, extension, target, or a Leapfrog name) = source column")
    p.add_argument("--inspect", action="store_true", help="show the columns and a suggested mapping; write nothing")
    p.add_argument("--exclude", nargs="+", default=[], metavar="COLUMN", help="source columns to keep out of Comment")
    p.add_argument("--no-comment", action="store_true", help="leave out the Comment column")
    p.add_argument("-o", "--out", type=pathlib.Path, help="output CSV")
    a = p.parse_args(argv)
    df, parse = read_table(a.table)
    if a.inspect:
        print(_inspect(df, parse))
        return
    if a.out is None:
        p.error("give -o/--out (or --inspect)")
    mapping = {}
    for item in a.map:
        k, sep, v = item.partition("=")
        if not sep:
            p.error(f"--map {item!r}: write FIELD=COLUMN")
        mapping[k.strip()] = v
    try:
        print(write_leapfrog_planned(df, mapping, a.out, comment=not a.no_comment, exclude=a.exclude))
    except ValueError as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
