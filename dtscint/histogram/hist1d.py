###########################################
### 1D HISTOGRAMS
###########################################
# Calculation:
#     edges = hist1d.choose_edges(values, n_bins=100)                     # or your own edges
#     counts, edges, centers, entries, underflow, overflow = hist1d.calculate_histogram(values, edges)
# For data read in chunks: fixed edges (e.g. edges_for_range(low, high, ...)), then add up the counts,
# underflows and overflows of calculate_histogram of every chunk.
#
# Plotting:
#     hist1d.ax_plot_histogram(ax, counts, edges, entries, underflow, overflow, xlabel="...")   # into an existing ax
#     hist1d.calculate_and_plot_histogram(values, "name", args, xlabel="...")                  # one plot file

import numpy as np

import dtscint.plot.utils as plot_utils
import dtscint.format.timestamp as timestamp_format
import dtscint.rootfile.utils as root_utils
import dtscint.rootfile.load as root_load

# -----------------------------------------
# calculation
# -----------------------------------------

### bin centers from bin edges
def centers_from_edges(edges):
    edges = np.asarray(edges, dtype=np.float64)
    return (edges[:-1] + edges[1:]) / 2

### bin edges for values between low and high
# - whole numbers over a range of at most max_whole_number_bins: one bin per value (centered on the value)
# - else n_bins equal bins from low to high (plus 1% on both sides, so that values exactly on the limits are inside)
def edges_for_range(low, high, whole_numbers, n_bins=50, max_whole_number_bins=300):
    low, high = float(low), float(high)
    if whole_numbers and (high - low) < max_whole_number_bins:
        return np.arange(np.floor(low) - 0.5, np.ceil(high) + 1.5, 1.0)
    if high == low:
        low, high = low - 0.5, high + 0.5
    pad = 0.01 * (high - low)
    return np.linspace(low - pad, high + pad, n_bins + 1)

### bin edges for the values of a histogram
# full_range=False: the bins cover only the central 99% of the values; the values outside are underflow / overflow
def choose_edges(values, n_bins=50, full_range=False):
    values = np.asarray(values)
    if len(values) == 0:
        return np.array([-0.5, 0.5])
    low, high = np.amin(values), np.amax(values)
    whole_numbers = values.dtype.kind in "iub" or bool(np.all(values == np.round(values)))
    if not whole_numbers and not full_range:
        percentile_low, percentile_high = np.percentile(values, (0.5, 99.5))
        if percentile_high > percentile_low:
            low, high = percentile_low, percentile_high
    return edges_for_range(low, high, whole_numbers, n_bins)

### histogram of data with the given bin edges
# returns (counts, edges, centers, entries, underflow, overflow) with entries + underflow + overflow = number of values
# (NaN values are counted nowhere). As in ROOT, a value exactly on the upper edge is overflow.
def calculate_histogram(data, edges):
    data = np.asarray(data)
    edges = np.asarray(edges, dtype=np.float64)
    inside = (data >= edges[0]) & (data < edges[-1])
    counts, _ = np.histogram(data[inside], bins=edges)
    underflow = int(np.sum(data < edges[0]))
    overflow = int(np.sum(data >= edges[-1]))
    entries = int(np.sum(counts))
    return counts, edges, centers_from_edges(edges), entries, underflow, overflow

### uncertainty of the bin counts: sqrt(N), at least min_stat_err
# returns (symmetric error, lower error, upper error); for now all three are the same
def calculate_hist_stat_err(hist, *, min_stat_err=1):
    err_hist = np.clip(np.sqrt(hist), a_min=min_stat_err, a_max=None)
    return err_hist

# -----------------------------------------
# plotting
# -----------------------------------------

# position of the info box: (xy in axes fraction, offset direction x, y, horizontal / vertical alignment)
INFO_LOCATIONS = {
    "top right":     ((1, 1),     (-1, -1), "right", "top"),
    "bottom right":  ((1, 0),     (-1, 1),  "right", "bottom"),
    "bottom left":   ((0, 0),     (1, 1),   "left", "bottom"),
    "top left":      ((0, 1),     (1, -1),  "left", "top"),
    "top center":    ((0.5, 1),   (0, -1),  "center", "top"),
    "bottom center": ((0.5, 0),   (0, 1),   "center", "bottom"),
    "center left":   ((0, 0.5),   (1, 0),   "left", "center"),
    "center right":  ((1, 0.5),   (-1, 0),  "right", "center"),
}

### add an info box with a text to an ax
def add_infobox(ax, info_str, info_font_size=10, info_loc="top right", info_box_alpha=0.7):
    if info_loc not in INFO_LOCATIONS:
        raise ValueError(f"Unknown info_loc \"{info_loc}\", allowed: {list(INFO_LOCATIONS.keys())}")
    xy, (dx, dy), ha, va = INFO_LOCATIONS[info_loc]
    offset = info_font_size + 0.5
    ax.annotate(info_str, xy=xy, xytext=(dx * offset, dy * offset), xycoords="axes fraction", textcoords="offset points",
                fontsize=info_font_size, horizontalalignment=ha, verticalalignment=va,
                bbox=dict(facecolor="white", edgecolor="lightgray", alpha=info_box_alpha))
    return ax

### draw already counted bins into ax: bars with error bands (sqrt(N), at least 1, none for empty bins) and an info box
# with entries, underflow, overflow, total, bin count and bin width
# scale:   factor for the x axis (e.g. 25 / 32 to show timestamps in ns); give bin_unit in the unit after scaling
# weights: optional factor per bin; the bar heights and their errors are multiplied by it
def ax_plot_histogram(ax, counts, edges, entries, underflow, overflow, xlabel="", log_scale=False, bin_unit=None, scale=1.0,
                      weights=None, info_loc="top right", ylim=None, power_limits=(-3, 4), add_info=True,
                      bin_width_digits=3, set_y_label=True, info_font_size=10, pluslabel="", show_plus_label=False):
    from matplotlib.ticker import ScalarFormatter
    counts = np.asarray(counts, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.float64) * scale
    centers = centers_from_edges(edges)
    widths = np.diff(edges)
    err_counts = calculate_hist_stat_err(counts)
    err_counts = np.where(counts > 0, err_counts, 0)
    # weights
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != counts.shape:
            raise ValueError(f"Expect weights of the same shape as the histogram {counts.shape}, not {weights.shape}")
        counts = weights * counts
        err_counts = weights * err_counts
    # bars and error bands
    ax.bar(centers, counts, width=widths, align="center", facecolor="tab:blue")
    ax.bar(centers, bottom=counts - err_counts, height=2 * err_counts, width=widths, align="center", hatch="xxx",
           fill=False, edgecolor="0.2", linestyle="")
    max_hist_val = np.amax(counts + err_counts) if len(counts) > 0 else 0
    min_hist_val = np.amin(counts - err_counts) if len(counts) > 0 else 0
    if max_hist_val <= 0:
        max_hist_val = 1  # empty histogram: still a valid y range
    # y range
    if not log_scale:
        if ylim is None:
            ax.set_ylim(bottom=0, top=max_hist_val * 1.1)
        elif ylim == "data":
            ax.set_ylim(bottom=min_hist_val * 0.9, top=max_hist_val * 1.1)
        else:
            ax.set_ylim(bottom=ylim[0], top=ylim[1])
        ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
        ax.yaxis.get_major_formatter().set_powerlimits(power_limits)  # 10^X power limits for prescale
    else:
        ax.set_yscale("log")
        if ylim is None:
            ax.set_ylim(bottom=0.5, top=max_hist_val * np.exp(1.1))
        elif ylim == "data":
            positive = counts[counts > 0]
            bottom = np.amin(positive) * np.exp(-1.01) if len(positive) > 0 else 0.5
            ax.set_ylim(bottom=bottom, top=max_hist_val * np.exp(1.01))
        else:
            ax.set_ylim(bottom=ylim[0], top=ylim[1])
    ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.xaxis.get_major_formatter().set_powerlimits(power_limits)  # 10^X power limits for prescale
    # info box with the histogram statistics
    if add_info:
        if len(widths) > 0 and np.allclose(widths, widths[0]):
            barwidth_str = f"{widths[0]:.{bin_width_digits}g}"
        else:
            barwidth_str = "variable"
        if bin_unit is not None:
            barwidth_str += f" {bin_unit}"
        info_str = (f"entries = {entries:,}\nunderflow = {underflow:,}\noverflow = {overflow:,}\n"
                    f"total = {entries + overflow + underflow:,}\nbin count = {len(centers):,}\nbin width = {barwidth_str}")
        if show_plus_label:
            info_str += f"\n{pluslabel}"
        add_infobox(ax, info_str=info_str, info_font_size=info_font_size, info_loc=info_loc)
    if set_y_label:
        ax.set_ylabel("Counts")
    ax.set_xlabel(xlabel)

### one histogram of values as one plot file <args.store_plots>/<name>.<args.format>
# edges: bin edges (default: choose_edges with args.n_bins bins); scale: factor for the x axis (e.g. 25 / 32 for ns)
# NaN / inf values are left out
def calculate_and_plot_histogram(values, name, args, xlabel="", title="", edges=None, full_range=False, log_scale=None,
                                 bin_unit=None, scale=1.0, weights=None, ylim=None, subdir=""):
    import matplotlib.pyplot as plt
    values = np.asarray(values)
    if values.dtype.kind == "f":
        values = values[np.isfinite(values)]
    if log_scale is None:
        log_scale = args.log_scale
    if edges is None:
        edges = choose_edges(values, n_bins=args.n_bins, full_range=full_range)
    counts, edges, centers, entries, underflow, overflow = calculate_histogram(values, edges)
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax_plot_histogram(ax, counts, edges, entries, underflow, overflow, xlabel=xlabel, log_scale=log_scale,
                      bin_unit=bin_unit, scale=scale, weights=weights, ylim=ylim)
    ax.set_title(title, fontsize=12)
    fig.tight_layout()
    plot_utils.save_figure(fig, name, args, subdir=subdir)

### time since the first entry in seconds, filled chunk by chunk (n_bins bins over the whole run)
def time_histogram(path, tree, branch, ts_first, ts_last, n_bins, chunk_size):
    duration_s = (float(ts_last) - float(ts_first)) * timestamp_format.TU_S
    # bins exactly from the first to the last entry (no padding: partly filled bins at the ends would look like a rate drop);
    # the upper edge a tiny bit above the last entry, so that it is not overflow
    edges = np.linspace(0, duration_s * (1 + 1e-9) + 1e-12, n_bins + 1)
    counts = np.zeros(len(edges) - 1, dtype=np.int64)
    entries, underflow, overflow = 0, 0, 0
    for start, stop in root_utils.chunk_ranges(root_load.number_of_rows(path, tree), chunk_size):
        ts = root_utils.finite_values(root_load.read_tree(path, tree, branches=[branch], start=start, stop=stop)[branch])
        seconds = (ts.astype(np.float64) - float(ts_first)) * timestamp_format.TU_NS * 1e-9
        chunk_counts, _, _, chunk_entries, chunk_underflow, chunk_overflow = calculate_histogram(seconds, edges)
        counts += chunk_counts
        entries += chunk_entries
        underflow += chunk_underflow
        overflow += chunk_overflow
    return counts, edges, entries, underflow, overflow

### histogram filled chunk by chunk: counts, underflow, overflow
class Histogram:
    def __init__(self, edges):
        self.edges = edges
        self.counts = np.zeros(len(edges) - 1, dtype=np.int64)
        self.underflow = 0
        self.overflow = 0

    def fill(self, values):
        counts, _, _, _, underflow, overflow = calculate_histogram(values, self.edges)
        self.counts += counts
        self.underflow += underflow
        self.overflow += overflow

    def total(self):
        return int(np.sum(self.counts)) + self.underflow + self.overflow

