###########################################
### DRAWING THE DT CHAMBER: cells of a superlayer coloured by a value
###########################################
# draw_cell_map draws all cells of one superlayer at their real position (mm): horizontal = the axis the superlayer
# measures (x for phi, y for theta), vertical = z. The half-cell shift between the layers is visible.
#
#     norm = dt_chamber_plot.color_norm(values, cells, log_scale=False)
#     mappable = dt_chamber_plot.draw_cell_map(ax, sl, values, norm, connected_cells=...)
#     fig.colorbar(mappable, ax=ax, label="rate [Hz]")
#
# Colours: cells with a readout channel are coloured by their value (values[sl, ly, wi]); cells with value 0 get a red
# outline (dead cells stand out); cells without a readout channel (not in connected_cells) are grey.

import numpy as np
import matplotlib as mpl
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle

import dtscint.geometry.dt_cells as dt_cells

COLOR_NOT_CONNECTED = "lightgray"   # cells without readout channel
COLOR_SUPERLAYER = "0.4"            # outline of the superlayer
COLOR_NO_HITS = "red"               # outline of cells with value 0
COLOR_LOW_HITS = "orange"
COLOR_HIGH_HITS = "lime"

# -----------------------------------------

### colour scale for the values of the given cells (linear from 0, or logarithmic from the smallest value > 0)
def color_norm(values, cells, log_scale=False):
    cell_values = np.array([values[cell] for cell in cells], dtype=np.float64)
    high = np.amax(cell_values) if len(cell_values) > 0 else 1.0
    if high <= 0:
        high = 1.0
    if log_scale:
        positive = cell_values[cell_values > 0]
        low = np.amin(positive) if len(positive) > 0 else high / 10
        if low >= high:
            low = high / 10
        return mpl.colors.LogNorm(vmin=low, vmax=high)
    return mpl.colors.Normalize(vmin=0, vmax=high)

### draw all cells of superlayer sl into ax, coloured by values[sl, ly, wi]; returns the mappable for the colour bar
# connected_cells: set of (sl, ly, wi) with a readout channel (default: all cells)
def draw_cell_map(ax, sl, values, norm, connected_cells=None, unusual=None, cmap="viridis"):
    if connected_cells is None:
        connected_cells = set(dt_cells.all_cells())
    h_axis = dt_cells.measured_axis(sl)
    v_axis = dt_cells.Z
    colormap = mpl.colormaps[cmap]

    colored, colored_values, grey, no_hits, low_hits, high_hits = [], [], [], [], [], []
    for ly in dt_cells.layers(sl):
        for wi in dt_cells.wires(sl, ly):
            low, size = dt_cells.cell_box(sl, ly, wi)
            rectangle = Rectangle((low[h_axis], low[v_axis]), size[h_axis], size[v_axis])
            if (sl, ly, wi) not in connected_cells:
                grey.append(rectangle)
                continue
            colored.append(rectangle)
            colored_values.append(values[sl, ly, wi])
            if (sl, ly, wi) in unusual["no_hits"]:
                no_hits.append(Rectangle((low[h_axis], low[v_axis]), size[h_axis], size[v_axis]))
            if (sl, ly, wi) in unusual["low"]:
                low_hits.append(Rectangle((low[h_axis], low[v_axis]), size[h_axis], size[v_axis]))
            if (sl, ly, wi) in unusual["high"]:
                high_hits.append(Rectangle((low[h_axis], low[v_axis]), size[h_axis], size[v_axis]))

    # one collection per kind of cell: much faster than one patch per cell
    ax.add_collection(PatchCollection(grey, facecolor=COLOR_NOT_CONNECTED, edgecolor="white", linewidth=0.3))
    mappable = PatchCollection(colored, cmap=colormap, norm=norm, edgecolor="white", linewidth=0.3)
    colored_values = np.array(colored_values, dtype=np.float64)
    if isinstance(norm, mpl.colors.LogNorm):
        colored_values = np.where(colored_values > 0, colored_values, np.nan)  # 0 cannot be shown on a log scale
    mappable.set_array(colored_values)
    mappable.cmap.set_bad("white")
    ax.add_collection(mappable)
    if len(no_hits) > 0:
        ax.add_collection(PatchCollection(no_hits, facecolor="none", edgecolor=COLOR_NO_HITS, linewidth=1.0, zorder=3))
    if len(low_hits) > 0:
        ax.add_collection(PatchCollection(low_hits, facecolor="none", edgecolor=COLOR_LOW_HITS, linewidth=1.0, zorder=3))
    if len(high_hits) > 0:
        ax.add_collection(PatchCollection(high_hits, facecolor="none", edgecolor=COLOR_HIGH_HITS, linewidth=1.0, zorder=3))

    # superlayer outline and axis range
    sl_low, sl_size = dt_cells.superlayer_box(sl)
    ax.add_patch(Rectangle((sl_low[h_axis], sl_low[v_axis]), sl_size[h_axis], sl_size[v_axis], facecolor="none",
                           edgecolor=COLOR_SUPERLAYER, linewidth=0.8))
    margin = 0.02 * sl_size[h_axis]
    ax.set_xlim(sl_low[h_axis] - margin, sl_low[h_axis] + sl_size[h_axis] + margin)
    ax.set_ylim(sl_low[v_axis] - 5, sl_low[v_axis] + sl_size[v_axis] + 5)
    ax.set_xlabel(f"{'xyz'[h_axis]} [mm]")
    ax.set_ylabel("z [mm]")
    return mappable