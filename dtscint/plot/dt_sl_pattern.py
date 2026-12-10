###########################################
### EVENT DISPLAY OF ONE SUPERLAYER PATTERN
###########################################
# Two panels for one pattern (see scripts/plot/plot-dt-sl-pattern-display.py):
#   top:    the cells of the superlayer around the pattern at their real position (horizontal: measured axis, vertical:
#           z, mm). Every dt hit of the time window is a dot in its cell, coloured by its time relative to the anchor
#           (hit of layer 3) of the pattern; several hits of one cell are drawn side by side. The cells of the pattern
#           have a thick black outline, the cells of competing patterns (sharing hits with it) a coloured dashed one.
#   bottom: the same hits against time (horizontal: ts - ts of the anchor, vertical: layer), the hits of the pattern
#           and of the competing patterns marked. The grey band is the time window of the pattern search, starting at
#           the earliest hit of the pattern.
#
#     sl_pattern_display.draw_pattern(ax_cells, ax_time, pattern, hits, competitors, ts_window, n_wires_around)
#
# pattern / competitors: dicts of one pattern each ({"idx", "sl", "pat_type", "wi" (4), "ts" (4), "dt_hit_idx" (4)}),
# hits: {branch: array} of the dt hits of the time window ("ts", "ly", "wi", "idx"), all of the superlayer of the pattern.

import numpy as np
import matplotlib as mpl
from matplotlib.patches import Rectangle

import dtscint.dt.sl_pattern as sl_pattern
import dtscint.format.timestamp as timestamp_format
import dtscint.geometry.dt_cells as dt_cells

COMPETITOR_COLORS = ["tab:red", "tab:blue", "tab:green", "tab:orange", "tab:purple", "tab:brown", "tab:pink", "tab:olive"]
MAX_COMPETITORS_DRAWN = len(COMPETITOR_COLORS)
CMAP = "coolwarm"

# -----------------------------------------

### name of a pattern for legends: "pattern <idx> (+a)"
def pattern_label(pattern):
    return f"pattern {pattern['idx']} ({sl_pattern.SHAPES[pattern['pat_type']]['name']})"

### lower corner (h, z) and size (h, z) of a cell in the drawing (h = the axis the superlayer measures)
def cell_rectangle(sl, ly, wi):
    low, size = dt_cells.cell_box(sl, ly, wi)
    h_axis = dt_cells.measured_axis(sl)
    return (low[h_axis], low[dt_cells.Z]), (size[h_axis], size[dt_cells.Z])

### outline of the cells of one pattern; inset (mm) shrinks the outline, so the outlines of several patterns are visible
def draw_pattern_outline(ax, pattern, color, linestyle, linewidth, inset, label):
    for ly in range(sl_pattern.N_LAYERS):
        (h, z), (width, height) = cell_rectangle(pattern["sl"], ly, int(pattern["wi"][ly]))
        ax.add_patch(Rectangle((h + inset, z + inset), width - 2 * inset, height - 2 * inset, fill=False, edgecolor=color,
                               linestyle=linestyle, linewidth=linewidth, label=label if ly == 0 else None, zorder=3))

### both panels of one pattern
def draw_pattern(ax_cells, ax_time, pattern, hits, competitors, ts_window, n_wires_around):
    sl = pattern["sl"]
    anchor_ts = int(pattern["ts"][sl_pattern.ANCHOR_LAYER])
    anchor_wi = int(pattern["wi"][sl_pattern.ANCHOR_LAYER])
    hit_dt_ns = (hits["ts"].astype(np.int64) - anchor_ts) * timestamp_format.TU_NS   # time of the hits relative to the anchor
    window_ns = ts_window * timestamp_format.TU_NS
    norm = mpl.colors.Normalize(vmin=-window_ns, vmax=window_ns)
    colormap = mpl.colormaps[CMAP]
    competitors = competitors[:MAX_COMPETITORS_DRAWN]

    # --- top: cells ---
    for ly in dt_cells.layers(sl):
        for wi in dt_cells.wires(sl, ly):
            if abs(wi - anchor_wi) > n_wires_around:
                continue
            (h, z), (width, height) = cell_rectangle(sl, ly, wi)
            ax_cells.add_patch(Rectangle((h, z), width, height, fill=False, edgecolor="0.7", linewidth=0.5, zorder=1))
            ax_cells.plot(h + width / 2, z + height / 2, marker=".", color="0.7", markersize=2, zorder=1)   # wire
            if ly == 0 or ly == 3:
                ax_cells.text(h + width / 2, z + (-0.35 if ly == 0 else 1.25) * height, str(wi), ha="center", va="center",
                              fontsize=6, color="0.5")
    # hits: dots in their cell, side by side if a cell has several hits
    hits_of_cell = {}
    for i in range(len(hits["ts"])):
        hits_of_cell.setdefault((int(hits["ly"][i]), int(hits["wi"][i])), []).append(i)
    for (ly, wi), rows in hits_of_cell.items():
        if abs(wi - anchor_wi) > n_wires_around:
            continue
        (h, z), (width, height) = cell_rectangle(sl, ly, wi)
        for k, i in enumerate(rows):
            x = h + width * (k + 1) / (len(rows) + 1)
            ax_cells.scatter(x, z + height / 2, s=40, color=colormap(norm(hit_dt_ns[i])), edgecolor="black", linewidth=0.5, zorder=4)
            ax_cells.text(x, z + height * 0.15, f"{hit_dt_ns[i]:.0f}", ha="center", va="center", fontsize=5, zorder=5)
    # pattern and competitors
    draw_pattern_outline(ax_cells, pattern, "black", "-", 2.0, 0.0, pattern_label(pattern))
    for k, competitor in enumerate(competitors):
        draw_pattern_outline(ax_cells, competitor, COMPETITOR_COLORS[k], "--", 1.2, 1.5 + 1.2 * k, pattern_label(competitor))
    ax_cells.set_aspect("equal")
    ax_cells.autoscale_view()
    h_name = "x" if dt_cells.measured_axis(sl) == dt_cells.X else "y"
    ax_cells.set_xlabel(f"{h_name} [mm]")
    ax_cells.set_ylabel("z [mm]")
    ax_cells.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    mappable = mpl.cm.ScalarMappable(norm=norm, cmap=colormap)

    # --- bottom: time ---
    ax_time.axvspan((int(np.amin(pattern["ts"])) - anchor_ts) * timestamp_format.TU_NS,
                    (int(np.amin(pattern["ts"])) - anchor_ts) * timestamp_format.TU_NS + window_ns, color="0.9", zorder=0,
                    label="time window of the pattern search")
    ax_time.scatter(hit_dt_ns, hits["ly"], c=hit_dt_ns, cmap=colormap, norm=norm, s=30, edgecolor="black", linewidth=0.5,
                    zorder=2, label="dt hits")
    for i in range(len(hits["ts"])):
        ax_time.text(hit_dt_ns[i], hits["ly"][i] + 0.18, str(int(hits["wi"][i])), ha="center", fontsize=6, color="0.3")
    row_of_idx = {}
    for i in range(len(hits["idx"])):
        row_of_idx[int(hits["idx"][i])] = i
    patterns_drawn = [(pattern, "black", 160, 2.0)]
    for k, competitor in enumerate(competitors):
        patterns_drawn.append((competitor, COMPETITOR_COLORS[k], 90 - 8 * k, 1.2))
    for drawn, color, size, linewidth in patterns_drawn:
        rows = [row_of_idx[int(idx)] for idx in drawn["dt_hit_idx"] if int(idx) in row_of_idx]
        ax_time.scatter(hit_dt_ns[rows], hits["ly"][rows], s=size, facecolor="none", edgecolor=color, linewidth=linewidth, zorder=3)
    ax_time.set_yticks(range(sl_pattern.N_LAYERS))
    ax_time.set_ylim(-0.6, sl_pattern.N_LAYERS - 0.4)
    ax_time.set_xlabel("ts - ts(anchor) [ns]   (numbers: wire)")
    ax_time.set_ylabel("layer")
    ax_time.grid(axis="x", alpha=0.3)
    ax_time.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    return mappable

