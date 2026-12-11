# geomodeltools

Reusable helpers for 3D geological modeling workflows.

## What it includes

- Geometry densification and point extraction for line and polygon features.
- Inward polygon buffering with optional PyVista point cloud output, with spacings
  derived from the map scale and an adaptive mode for narrow polygons.
- DEM-based Z assignment using OpenTopography rasters.
- Leapfrog colour files (.lfc) and ArcGIS symbology readers (`geomodeltools.colour`).
- Basin base surfaces for sedimentary cover (`geomodeltools.basin`, see below).
- Unit colours from the ICS/CGMW chart with a CIEDE2000 distinguishability check (`geomodeltools.palette`, `docs/unit_colours.md`).
- Swath (drift) analysis, blocks against composites by panel and estimation unit (`geomodeltools.swath`, contract in `docs/swath_contract.md`); the browser tool `swath_local` is checked against the same golden data.
- Drillhole depth tables and traces in real coordinates, OMF v1 files written and read with no extra dependency, and DXF / OBJ /
  CSV export (`geomodeltools.drillholes`, `geomodeltools.omf_io`, `geomodeltools.export`, see below).
- Contact orientation from outcrop traces, the rule of V's as a plane fit (`geomodeltools.contacts`, `docs/contact_orientation.md`).
- Leapfrog Geo planned drillholes: any table of proposed holes written as the CSV Leapfrog's planned-drillhole import reads
  (`write_leapfrog_planned`, `geomodeltools-planned`, see below).

- Quick EDA and contact plots for numeric and categorical unit attributes (`quick_eda`,
  `categorical_eda`, `cat_vs_cat`, `contact_plot`; module `geomodeltools.contact_plots`, not to be confused with `geomodeltools.contacts`, the rule-of-V orientation), also from the command line.
- The EDA and contact payloads are a contract (`docs/plots_contract.md`) with golden data; the browser tool `geoplots_local` reproduces them in JavaScript.
- A self-contained, interactive HTML report of the same plots (`write_html`): open it in
  any browser, no server, no Node, nothing to install.

## Install

From GitHub (a fixed version, no Git needed):

```bash
pip install https://github.com/ramaguirre/geomodeltools/archive/refs/tags/v0.12.0.zip
```

For development, from a clone of this repo:

```bash
pip install -e .
```

## OpenTopography API key

Downloading DEMs needs a free OpenTopography API key. No key is bundled with the
package; each user registers their own:

1. Sign in (or create an account) at https://portal.opentopography.org, open your
   **MyOpenTopo** dashboard, click **Get an API Key**, then **Request API key**, and copy it.
2. Save it as the user environment variable `OPENTOPOGRAPHY_API_KEY`:
   - Windows: Start menu > type "environment variables" > **Edit environment variables
     for your account** > **New** > Name `OPENTOPOGRAPHY_API_KEY`, Value: your key.
     Or in PowerShell:
     `[Environment]::SetEnvironmentVariable("OPENTOPOGRAPHY_API_KEY", "<your key>", "User")`
   - macOS / Linux: add `export OPENTOPOGRAPHY_API_KEY="<your key>"` to `~/.bashrc` or `~/.zshrc`.
3. Close and reopen your editor so it picks up the variable.

You can also pass `api_key="..."` to `add_z_from_opentopography` /
`download_opentopography_dem`. If `out_tiff_path` already exists, it is reused and
no key is needed.

## Sample data

Public SERNAGEOMIN geological map GIS packages (source and copyright: SERNAGEOMIN)
are attached to the
[`sample-data-sernageomin`](https://github.com/ramaguirre/geomodeltools/releases/tag/sample-data-sernageomin)
release, not committed to the repo. Download them into `sample_data/sernageomin/`
(git-ignored):

```bash
gh release download sample-data-sernageomin -R ramaguirre/geomodeltools -D sample_data/sernageomin
```

### Example notebook

[`notebooks/example_sernageomin_m201_points.ipynb`](notebooks/example_sernageomin_m201_points.ipynb)
runs the full workflow on the M201 *Carrizalillo – El Tofo* 1:100,000 map. It downloads the
release zip itself, clips the geological units to an area of interest of about 37 × 55 km,
reprojects to PSAD56 / UTM 19S, buffers the polygons into about 207k labelled points with
`map_scale=100_000, adaptive=True`, optionally adds DEM elevations, and exports GeoPackage,
CSV and VTK files to `notebooks/outputs/m201_example/`. It also compares fixed rings with
the adaptive mode.

The notebook also shows a datum pitfall. Converting SIRGAS 1995 (the CRS of the SERNAGEOMIN
data, EPSG:31994) directly to EPSG:24879 with `to_crs` uses PROJ's *ballpark* transformation,
which applies no datum shift and leaves every point about 460 m out. Go through WGS 84 instead:
`gdf.to_crs(4326).to_crs(24879)`. That route uses EPSG *PSAD56 to WGS 84 (16)*, which is
accurate to about 17 m.

## Quick example

```python
from pathlib import Path
import geopandas as gpd
from geomodeltools import bufferize_2d_polygons, add_z_from_opentopography

gdf = gpd.read_file("my_polygons.shp")
# map_scale sets simplification, point spacing and buffer distances from the map's
# drawing precision; adaptive=True gives narrow units (dykes, thin beds) a centreline
# so no polygon is left without points. See the bufferize_2d_polygons docstring.
pts = bufferize_2d_polygons(
    gdf, feature_cols=["unit"], map_scale=100_000, adaptive=True, return_polydata=False
)
pts_z, dem_path = add_z_from_opentopography(
    pts,
    out_tiff_path=Path("data/dem.tif"),
    margin_m=0,
)
```

### Lines (faults, contacts, traces)

Lines need no buffering: densify them, drape them on the DEM, and export one point per
vertex. `densify_geometries` adds vertices so none is more than `spacing` apart (the
original vertices are kept), `add_z_from_opentopography` samples the DEM at every vertex,
and `geometries_to_points` writes x/y/z points that keep the line's attributes plus
`part_id` (for multi-part lines) and `vertex_id` (order along the line).

```python
from geomodeltools import densify_geometries, add_z_from_opentopography, geometries_to_points

faults = gpd.read_file("my_faults.shp")                  # LineString / MultiLineString
dense = densify_geometries(faults, spacing=25)           # a vertex at least every 25 m
draped, dem_path = add_z_from_opentopography(dense, out_tiff_path=Path("data/dem.tif"))
pts = geometries_to_points(draped)                       # x/y/z + attributes, per vertex
pts[["geometry_x", "geometry_y", "z", "name", "part_id", "vertex_id"]].to_csv("faults_xyz.csv", index=False)
```

The DEM value is the cell the vertex falls in (no interpolation), so pick `spacing`
near the DEM resolution (about 30 m for the 1 arc-second products); a finer spacing only
repeats values.

By default, `add_z_from_opentopography` assumes PSAD56 / UTM zone 19S
(EPSG:24879) for inputs with no CRS set, and writes the DEM GeoTIFF in that
same CRS. Pass `crs=...` to target a different UTM zone or datum.

## Drillhole tables, traces and 3D export

Plain library code for notebooks and apps: desurveyed depth tables, drillhole traces as polylines, and files a 3D package
opens. numpy and pandas only, except DXF (`pip install geomodeltools[dxf]`, which adds ezdxf).

```python
from geomodeltools import (interval_table, point_table, traces, LineSet, PointSet, write_omf, read_omf,
                           write_dxf, write_obj, write_csv)

# HOLEID, FROM, TO, the interval columns, then TOP_X/Y/Z, MID_X/Y/Z, BOTTOM_X/Y/Z
assays = interval_table(collars, surveys, intervals)
# HOLEID, DEPTH, the point columns, then X, Y, Z (for a table of depths along the holes)
structures = point_table(collars, surveys, picks, depth="MD")
write_csv("assays_xyz.csv", assays)

holes = traces(collars, surveys)                     # one Polyline per hole, named by hole id
write_omf("project.omf", [
    LineSet.from_polylines("drillholes", holes, names_as="HOLEID"),  # all traces in one line set, each segment tagged with its hole
    PointSet("assay midpoints", assays[["MID_X", "MID_Y", "MID_Z"]], {"cu": assays["CU"]}),
], name="project", units="m")
elements = read_omf("project.omf")                   # PointSet / LineSet / Surface objects
write_dxf("traces.dxf", holes)                       # 3D polylines, one layer per hole (layer="..." for one layer)
write_obj("traces.obj", holes)                       # OBJ "l" lines; a Surface becomes "f" faces in both
```

Column names are found as in `desurvey_intervals` (or passed: `hole=`, `xyz=`, `at=`, `from_=`, ...), and so is the dip:
`dip_positive_down=True` by default, as in Leapfrog's survey export; pass `dip_positive_down=False` for tables that store dip
negative-down. Holes that cannot be placed (no survey and no direction on the collar, a repeated survey depth) are left out with a
warning, never guessed.

`Polyline` is a name and N x 3 float64 vertices; `PointSet`, `LineSet` and `Surface` are the same idea for points (with scalar
data), segments (with numbers or text per segment) and triangles. A merged line set keeps which polyline each segment came from
(`names_as`, written as OMF text data on segments), so `to_polylines()`, DXF and OBJ export, and other packages reading the file
still tell the holes apart. Everything stays in real coordinates: float64 keeps well under a millimetre at UTM magnitudes.
`write_omf` writes OMF v1 (the format of the `omf` 1.x package, which Leapfrog Geo and other packages import): a 60-byte header,
zlib-compressed arrays and a JSON index. The tests check that the `omf` package itself opens these files; it is a test
dependency only.

**Curved polylines and sides.** A `Polyline` can also carry Bezier handles and sides, as drawn in geoview
(`edit_polyline(curve=True, sides=True)`): `controls` (N x 2 x 3, the incoming and outgoing handle of each vertex; segment k
is the cubic Bezier through `vertices[k]`, `controls[k, 1]`, `controls[k + 1, 0]`, `vertices[k + 1]`) and `normals` (N x 3,
the side each vertex faces). Both are optional; without them a polyline is straight segments, as before.

```python
line = Polyline.from_edit(edit)            # geoview's PolylineEdit: handles and sides kept
line.curved, line.length                   # length along the curve
line.curve_points(step=1.0)                # points along the curve, about 1 m apart, vertices included
write_omf("lines.omf", [line])             # other software sees the curve; read_omf gives back the editable line
write_dxf("lines.dxf", [line])             # DXF and OBJ: the curve's shape only (points along it), no handles or sides
```

In OMF the line's geometry is the points along the curve, so Leapfrog and other readers show its true shape; the vertices,
handles and sides are kept as JSON in the element's description (`{"geomodeltools_polyline": 1, ...}`), which `read_omf`
turns back into the curved `Polyline`.

### Drillhole sets

A set is one collar table, at most one survey table (without one, each hole is oriented by its collar's azimuth and dip), and
any number of interval tables and depth-point tables, as Leapfrog Geo groups them. Every table has a **spec** (`TableSpec`): what
the table is, and for each column its role (hole id, X, from...), type (number, category, text, date, colour), unit and whether it
is kept. A spec is guessed, reviewed, confirmed, and saved beside the data, so the same files open again without questions and
nothing downstream guesses column names.

The short way: name the columns yourself (files or DataFrames), then desurvey any table of those holes in one call:

```python
from geomodeltools import DrillholeSet

s = DrillholeSet.from_columns("Collar.csv", "Survey.csv", hole="HOLEID", x="EAST", y="NORTH", z="RL", length="DEPTH",
                              at="DEPTH", azimuth="AZIMUTH", dip="DIP", name="Centinela")   # survey_hole= if it names the id differently
assays = s.desurvey_table("assays.csv", hole="BHID", from_="FROM", to="TO")   # + TOP/MID/BOTTOM_X/Y/Z
samples = s.desurvey_table(samples_df, hole="BHID", from_="DEPTH")            # to=None: points, + X/Y/Z
```

Nothing is guessed but the collar's hole length when it is not named (a column with a usual name, else the deepest survey
station) and the dip convention when `dip_positive_down` is not given (from the dips' signs, said in `s.dip_note`). The table
comes back with every row and column as given, names and order kept; rows of holes that could not be placed have empty
coordinates and the holes are in `result.attrs["skipped"]`. `name=` also keeps the table in the set, so `s.save(...)` writes it.

The guessing way, for files you have not seen:

```python
from geomodeltools import DrillholeSet, NeedsReview, read_table, guess_table

# one call: read (delimiter, decimal comma, encoding found), guess, and stop if anything is unsure
try:
    s = DrillholeSet.onboard(folder, ["collar.csv", "survey.csv", "intervals.csv"], "Centinela 2025")
except NeedsReview as e:
    print(e)               # e.g.  intervals.csv: CU (89% numbers; 1 values are detection-limit codes (e.g. '<0.01'))
s = DrillholeSet.onboard(folder, files, "Centinela 2025",
                         edits={"intervals.csv": {"CU": {"unit": "%"}, "OBS": {"selected": False}}})   # {} accepts a guess

for issue in s.validate():  # duplicate collars, FROM >= TO, overlaps, holes with no survey, unread values, DDH-01 vs DDH01...
    print(issue)
s.save(folder / "centinela_2025.dhset.yaml")        # the specs only (YAML; paths relative to it), never the data
s = DrillholeSet.open(folder / "centinela_2025.dhset.yaml")   # next time; new columns are guessed and listed in s.review
s.interval_table("intervals")                         # TOP/MID/BOTTOM X/Y/Z, columns taken from the specs

# step by step: the guess says how sure it is and why
df, parse = read_table(folder / "intervals.csv")
g = guess_table(df, "intervals.csv", known_holes=s.holes())
print(g)                   # kind, then per column: role, dtype, unit, confidence and reasons ("<- review" under 0.8)
spec = g.to_spec("assays", path="intervals.csv", parse=parse, edits={"CU": {"unit": "%"}})
```

A set built from tables alone (`DrillholeSet("campaign", collars, surveys)`) guesses its specs from the column names, as before.
`group_tables` sorts loaded tables into sets by the holes they share, so two campaigns loaded together stay apart:

```python
from geomodeltools import DrillholeSet, group_tables, drillhole_role

g = group_tables({"collars_2025": c1, "survey_2025": s1, "assays_2025": a1,
                  "collars_2026": c2, "survey_2026": s2, "assays_2026": a2, "structures": st})
g.sets          # two DrillholeSet, named after their collar tables, each with its survey, interval and point tables
g.unsure        # tables it would not place by itself (why, and the share of their holes in each set's collars)
g.other         # tables that are not drillhole data (e.g. free X/Y/Z points that carry a hole id)

s = g.sets[0]
s.add("lith", lith)                    # a table moved in by hand (its role from its columns, or role="points")
s.remove("assays_2025")                # and out again
s.desurvey()                           # every interval and point table in real coordinates (TOP/MID/BOTTOM X/Y/Z, or X/Y/Z)
s.traces()                             # one Polyline per hole
```

`drillhole_role(df)` says what a table is from its columns: hole id + from + to are intervals; hole id + depth + azimuth + dip
(no X/Y/Z) a survey; hole id + X/Y/Z with one row per hole collars; hole id + depth a point table (depth points along the
holes). A table joins a set when at least half its holes are in the set's collars and clearly more than in any other set's; a
second survey table for a set is never taken silently.

### Leapfrog planned drillholes

Any table of proposed holes (any delimiter, encoding or decimal comma) written as Leapfrog Geo's planned-drillhole CSV:
`Drillhole Name, Easting, Northing, Elevation, Azimuth, Dip, Lift Rate, Drift Rate, Distance, Extension, Target Depth, Comment`.
The writer does not guess columns: give a mapping (columns already named as Leapfrog names them need none). Dips are written
positive downwards (negative ones are flipped and reported), blank lift / drift / distance / extension become 0 / 0 / 10 / 0, rows
with no collar, azimuth, dip or target depth are left out with the reason, and every other non-empty cell goes into `Comment` as
a dict. Collars at the same place with different elevations are noted.

```bash
geomodeltools-planned plan.csv --inspect          # columns, sample values, a suggested mapping to review
geomodeltools-planned plan.csv --map hole=Pozo x=Este y=Norte z=Cota azimuth=Az dip=Incl target=Largo -o plan_LFGEO.csv
```

```python
from geomodeltools import read_table, write_leapfrog_planned
df, _ = read_table("plan.csv")
print(write_leapfrog_planned(df, {"hole": "Pozo", "x": "Este", "y": "Norte", "z": "Cota", "azimuth": "Az", "dip": "Incl",
                                  "target": "Largo"}, "plan_LFGEO.csv", exclude=["Notas internas"]))
```

## Basin base surfaces (`geomodeltools.basin`)

Builds, outside the modelling software, the base surface of a sedimentary basin (or a network of thin river-bed
polygons) from a polygon and a DEM. Surfaces only: no booleans, no solids. Install the extra with
`pip install geomodeltools[basin]` (needs scipy, triangle, matplotlib); import it as `from geomodeltools import basin`.

The base is the DEM minus `z_max * (1 - exp(-d / L))` inside the polygon (`d` = distance to the ring, so the basin
meets the topography exactly on its edge) and above the DEM outside it (`h_min * smoothstep + h_slope * |d|`), so it
works as a cutter in a chronology. Top and base share one graded constrained Delaunay triangulation of the whole box.
`build_basin_surface(...)` writes PLY (local frame), OBJ (real coordinates), a frame JSON, a QA JSON and a transects plot,
and prints QA: degenerate/flipped triangles, angle stats, `|Z_base - Z_top|` on the ring, inside/outside sign checks and
the basin volume.

## Quick EDA and contact plots

Exploratory plots for a drillhole/model table: how a numeric or categorical attribute
behaves overall, by geological unit, or across the boundary between two units. Every
function returns a matplotlib `Figure` (nothing is saved unless you call `fig.savefig(...)`
yourself), so they work the same in a notebook or a script.

```python
from geomodeltools import quick_eda, categorical_eda, cat_vs_cat, contact_plot

# Numeric variable, split by geological unit: probability plot, violin, CoV by unit
fig = quick_eda(df, value="cu_pct", category="lithology", log=True)

# A categorical column alone: frequency bar chart
fig = categorical_eda(df, category="alteration")

# Two categorical columns: alteration composition within each lithology
fig = cat_vs_cat(df, category_x="lithology", category_y="alteration")

# Contact plot: how cu_pct (or, with category=..., a categorical column) changes with
# distance from the boundary between two units. kind="profile" (default) draws a single
# mean/median line; kind="boxplot" draws a literal box per distance bin instead
# (Funciones_RAguirre.contact_boxplots' style).
fig = contact_plot(
    df, coords=["x", "y", "z"], unit="lithology",
    inside="Sulfide", outside="Waste", value="cu_pct", kind="boxplot",
)
```

Same thing from a terminal, no Python needed:

```bash
geomodeltools-eda data.csv --value cu_pct --category lithology --log -o eda.png
geomodeltools-contact data.csv --coords x y z --unit lithology \
    --inside Sulfide --outside Waste --value cu_pct -o contact.png
```

`contact_plot` (and the CLI's `--inside`/`--outside`) accept more than one unit code per
side, and an optional `contact=`/`--contact` code for points that sit exactly on the
boundary. `weight=`/`--weight` applies to every function above. See each function's
docstring for the rest of the knobs (`bin_width`, `n_bins`, `agg`, `normalize`, ...).

This started from the EDA and contact-plot functions in the private `Funciones_RAguirre`
repo (`quick_eda`, `violin_by_cat`, `contact_interactive_cutoff`, `bar_cat_vs_cat`...),
rewritten here with no Jupyter/seaborn dependency and a `scipy.spatial.cKDTree` distance
calculation in place of the original's batched `cdist` loop. That repo is unchanged and
stays the reference implementation.

The CoV panel in `quick_eda` is a scatter of std vs. mean, one labelled point per
category — points on the same line through the origin share a coefficient of variation —
matching `Plotting_Functions_RAguirre.var_coeff`, not a bar chart of `std / mean`.

## Soft-boundary (gradational contact) matrix of box plots

For a contact known to be gradational rather than sharp: a matrix of contact box plots
(`Funciones_RAguirre.contact_boxplots`' style — a literal box per distance bin, see above),
one panel per unit pair, each spanning that pair's own "how far is the gradation" distance.

```python
import pandas as pd
from geomodeltools import plot_soft_boundary_boxplots

# matrix.loc[neighbor, target] = how far the gradation extends (m); 0/missing = no panel
matrix = pd.DataFrame(0.0, index=["Sulfide", "Waste"], columns=["Sulfide", "Waste"])
matrix.loc["Waste", "Sulfide"] = 15.0   # Sulfide's panel spans +/-15 m across the contact
matrix.loc["Sulfide", "Waste"] = 20.0   # Waste's panel spans +/-20 m

fig = plot_soft_boundary_boxplots(df, coords=["x", "y", "z"], value="cu_pct", unit="lithology",
                                   soft_boundary_matrix=matrix, n_bins=8)
```

This is also useful on its own as `contact_plot(..., kind="boxplot")` for a single pair,
without a matrix.

`soft_boundary_values` is a separate, lower-level function: the per-unit "hard"
(strict within-unit) vs. "soft" (neighbours within `soft_boundary_matrix`'s threshold
pooled in) populations, generalising `Geostats_RA.soft_boundary_samples`'s merged-column
result (reusing this package's own `distance_to_contact`, not a second distance
implementation) with "hard"/"soft"/each neighbour's own slice kept separate instead of
merged into one column.

This generalises `Funciones_RAguirre.Geostats_RA.soft_boundary_samples` (same pooling
rule, via this package's own `distance_to_contact`) with "hard" and "soft" kept separate
instead of merged into one column, and the per-neighbour slices kept separate too. No
box-plot companion to that function exists in the reference code, so the one-panel-per-
unit matrix layout here is this package's own design, not a port — flag it if it doesn't
match what you had in mind.

## HTML report (interactive, no Python needed to view)

`write_html` builds one HTML file with dropdowns for every numeric/categorical column you
give it, Plotly charts (pan/zoom/hover), and a tab per kind of plot (Numeric, Categorical,
Pairs, Contacts). It is self-contained — Plotly is inlined, not loaded from a CDN — so it
opens straight from disk and can be emailed or dropped in a shared folder.

```python
from geomodeltools import write_html

write_html(
    df, "report.html",
    numeric=["cu_pct", "au_gpt"],        # each gets an overall panel + one per categorical column
    categorical=["lithology", "alteration"],  # each gets a frequency panel; auto-paired for composition
    contacts=[{                           # each scenario gets a profile and/or composition panel
        "coords": ["x", "y", "z"], "unit": "lithology",
        "inside": "Sulfide", "outside": "Waste",
        "value": "cu_pct", "category": "alteration",
        "label": "Sulfide / Waste contact",
    }],
    weight="length",
)
```

Or from a terminal (contact scenarios go in a small JSON file — see `build_report`'s
docstring for the full set of keys each one takes):

```bash
geomodeltools-report data.csv --numeric cu_pct au_gpt --categorical lithology alteration -o report.html
```

Everything is computed once in Python (`build_report`, via the same `*_data()` functions
`quick_eda`/`categorical_eda`/`cat_vs_cat` use for their static figures) and shipped to the
browser as JSON; the JS only turns that into Plotly traces; it never recomputes a
probability position, a weighted mean or a contact-distance bin itself — so the numbers in
the report and in a `quick_eda(...)` figure never drift apart. Only histogram/violin/bar
shapes are built from raw values client-side, which is Plotly's own job, the same as
matplotlib's `ax.hist`/`ax.violinplot` do it internally.

`src/geomodeltools/static/plotly.min.js` is vendored (copied from the `swath_local` repo's
own vendoring of it); see `THIRD-PARTY-NOTICES.md`. `static/report.js` is hand-written plain
JS with no build step — edit it directly, no bundler to run.
