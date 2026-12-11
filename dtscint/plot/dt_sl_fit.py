###########################################
### DRAWING SUPERLAYER FITS: cells, dt hits and fitted tracks in the chamber frame
###########################################
# Everything is drawn at the real position in the chamber (mm): horizontal = the axis the superlayer measures (x for the
# phi superlayers, y for the theta superlayer), vertical = z. Used by the event displays
#     scripts/plot/plot-dt_sl_fit-display.py       one sl fit in its superlayer
#     scripts/plot/plot-dt_hit_group-display.py    all dt hits and sl fits of one hit group, phi view and theta view
#
# A fit (one row of format/dt_sl_fit.py as a dict) is drawn as
#   - its track h(z) = h_wire3 + x0 + (z - z_wire3) * tan_alpha (h_wire3, z_wire3: wire of layer 3 of the pattern),
#   - for every hit a drift circle around the wire with radius v * td (thin), the hit position on the side of its
#     laterality (filled marker) and the mirrored position (open marker).

import numpy as np
import matplotlib as mpl
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, Rectangle

import dtscint.dt.drift as drift
import dtscint.dt.sl_fit as sl_fit
import dtscint.dt.sl_pattern_shapes as sl_pattern_shapes
import dtscint.format.timestamp as timestamp_format
import dtscint.geometry.dt_cells as dt_cells

N_LAYERS = 4
FIT_COLORS = ["black", "tab:red", "tab:blue", "tab:green", "tab:orange", "tab:purple", "tab:brown", "tab:pink", "tab:olive", "tab:cyan"]

# -----------------------------------------
# fits
# -----------------------------------------

### one fit (row i of a table read from a dt_sl_fit tree) as a dict with python numbers for the scalar branches
def fit_of_row(rows, i):
    fit = {}
    for branch in rows:
        fit[branch] = rows[branch][i]
    for branch in ["sl", "pat_type", "lat_idx", "fit_ok", "n_lat_ok"]:
        fit[branch] = int(fit[branch])
    fit["idx"] = int(fit["idx"])
    return fit

### name of a laterality, e.g. [-1, 1, -1, 1] -> "lrlr"
def laterality_name(lat):
    name = ""
    for value in lat:
        name += "r" if value > 0 else "l"
    return name

### short description of a fit for legends: "fit 123: SL 1 +a lrlr, chi2/ndf 0.4"
def fit_label(fit):
    shape = sl_pattern_shapes.SHAPES[fit["pat_type"]]
    return f"fit {fit['idx']}: SL {fit['sl']} {shape['name']} {laterality_name(fit['lat'])}, chi2/ndf {fit['chi2_ndf']:.2f}"

### position of the wire of layer 3 of the fit (horizontal, z) in the chamber frame (mm)
def reference_wire(fit):
    return dt_cells.wire_position(fit["sl"], sl_fit.REFERENCE_LAYER, int(fit["wi"][sl_fit.REFERENCE_LAYER]))

### horizontal track position of the fit at the heights z (mm, chamber frame)
def track_position(fit, z, x0=None, tan_alpha=None):
    h3, z3 = reference_wire(fit)
    if x0 is None:
        x0 = fit["x0"]
    if tan_alpha is None:
        tan_alpha = fit["tan_alpha"]
    return h3 + x0 + (np.asarray(z) - z3) * tan_alpha

### the other lateralities of the fit which are within the bounds, fitted again: list of (name, chi2_ndf, x0, tan_alpha)
def other_lateralities(fit):
    shape = sl_pattern_shapes.SHAPES[fit["pat_type"]]
    x_wire, z_wire = sl_fit.shape_frame(fit["sl"], shape)
    ts = fit["ts"].astype(np.int64)
    ts_rel = (ts - ts[sl_fit.REFERENCE_LAYER]).astype(np.float64)[None, :]
    v = drift.velocity_mm_per_tu(fit["vd"])
    others = []
    for k, lat in enumerate(shape["lateralities"]):
        if k == fit["lat_idx"] or fit["lat_ok"][k] != 1:
            continue
        result = sl_fit.fit_laterality(ts_rel, lat, x_wire, z_wire, v, 1.0)
        others.append((laterality_name(lat), float(fit["lat_chi2_ndf"][k]), float(result["x0"][0]), float(result["tan_alpha"][0])))
    return others

# -----------------------------------------
# drawing
# -----------------------------------------

### lower corner (h, z) and size (h, z) of a cell in the drawing
def cell_rectangle(sl, ly, wi):
    low, size = dt_cells.cell_box(sl, ly, wi)
    h_axis = dt_cells.measured_axis(sl)
    return (low[h_axis], low[dt_cells.Z]), (size[h_axis], size[dt_cells.Z])

### outlines and wires of the cells of superlayer sl whose horizontal range overlaps [h_low, h_high]
# label_wires: wire numbers above layer 3 and below layer 0
def draw_cells(ax, sl, h_low, h_high, label_wires=True):
    rectangles = []
    wires_h = []
    wires_z = []
    for ly in dt_cells.layers(sl):
        for wi in dt_cells.wires(sl, ly):
            (h, z), (width, height) = cell_rectangle(sl, ly, wi)
            if h + width < h_low or h > h_high:
                continue
            rectangles.append(Rectangle((h, z), width, height))
            wires_h.append(h + width / 2)
            wires_z.append(z + height / 2)
            if label_wires and (ly == 0 or ly == 3):
                ax.text(h + width / 2, z + (-0.3 if ly == 0 else 1.3) * height, str(wi), ha="center", va="center", fontsize=6, color="0.5", clip_on=True)
    ax.add_collection(PatchCollection(rectangles, facecolor="none", edgecolor="0.75", linewidth=0.5, zorder=1))
    ax.plot(wires_h, wires_z, linestyle="none", marker=".", color="0.6", markersize=2, zorder=1)

### dt hits as dots in their cells, coloured by time (ns) relative to ts_reference; several hits of a cell side by side
# hits: {branch: array} with "ts", "sl", "ly", "wi"; only the hits of superlayer sl inside [h_low, h_high] are drawn
def draw_hits(ax, sl, hits, ts_reference, norm, cmap, h_low, h_high, label_times=True, size=30):
    colormap = mpl.colormaps[cmap]
    hits_of_cell = {}
    for i in range(len(hits["ts"])):
        if int(hits["sl"][i]) != sl:
            continue
        hits_of_cell.setdefault((int(hits["ly"][i]), int(hits["wi"][i])), []).append(i)
    for (ly, wi), rows in hits_of_cell.items():
        (h, z), (width, height) = cell_rectangle(sl, ly, wi)
        if h + width < h_low or h > h_high:
            continue
        for k, i in enumerate(rows):
            t_ns = (int(hits["ts"][i]) - ts_reference) * timestamp_format.TU_NS
            x = h + width * (k + 1) / (len(rows) + 1)
            ax.scatter(x, z + height / 2, s=size, color=colormap(norm(t_ns)), edgecolor="black", linewidth=0.4, zorder=4)
            if label_times:
                ax.text(x, z + 0.12 * height, f"{t_ns:.0f}", ha="center", va="center", fontsize=5, zorder=5, clip_on=True)

### outline of the 4 cells of a fit
def draw_fit_cells(ax, fit, color, linewidth=1.5, inset=0.0):
    for ly in range(N_LAYERS):
        (h, z), (width, height) = cell_rectangle(fit["sl"], ly, int(fit["wi"][ly]))
        ax.add_patch(Rectangle((h + inset, z + inset), width - 2 * inset, height - 2 * inset, fill=False, edgecolor=color,
                               linewidth=linewidth, zorder=3))

### track of a fit between z_low and z_high, with drift circles, hit positions (filled) and mirrored positions (open)
def draw_fit(ax, fit, color, z_low, z_high, label=None, linestyle="-", draw_hits=True):
    z = np.array([z_low, z_high])
    ax.plot(track_position(fit, z), z, color=color, linestyle=linestyle, linewidth=1.2, label=label, zorder=6)
    if not draw_hits:
        return
    v = drift.velocity_mm_per_tu(fit["vd"])
    for ly in range(N_LAYERS):
        h_wire, z_wire = dt_cells.wire_position(fit["sl"], ly, int(fit["wi"][ly]))
        distance = max(float(fit["td"][ly]) * v, 0.0)
        ax.add_patch(Circle((h_wire, z_wire), distance, fill=False, edgecolor=color, linewidth=0.6, alpha=0.6, zorder=5))
        side = int(fit["lat"][ly])
        ax.plot(h_wire + side * distance, z_wire, marker="o", markersize=4, color=color, zorder=7)
        ax.plot(h_wire - side * distance, z_wire, marker="o", markersize=4, markerfacecolor="none", markeredgecolor=color,
                markeredgewidth=0.6, zorder=7)

### the other lateralities of a fit (within the bounds) as thin dashed tracks
def draw_other_lateralities(ax, fit, z_low, z_high):
    z = np.array([z_low, z_high])
    linestyles = ["--", ":", "-."]
    for k, (name, chi2_ndf, x0, tan_alpha) in enumerate(other_lateralities(fit)):
        ax.plot(track_position(fit, z, x0=x0, tan_alpha=tan_alpha), z, color="0.4", linestyle=linestyles[k % len(linestyles)],
                linewidth=0.9, label=f"other laterality {name}, chi2/ndf {chi2_ndf:.2f}", zorder=5)

### z range (mm) of the cells of a list of superlayers
def z_range(sls):
    z_low, z_high = np.inf, -np.inf
    for sl in sls:
        for ly in dt_cells.layers(sl):
            (_, z), (_, height) = cell_rectangle(sl, ly, dt_cells.wires(sl, ly)[0])
            z_low = min(z_low, z)
            z_high = max(z_high, z + height)
    return z_low, z_high
