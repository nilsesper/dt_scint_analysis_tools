#################################################################
### groups of superlayer patterns close in time: how many candidates are left after the meantimer cut
# Groups: per superlayer, the patterns sorted by the time of their anchor (hit of layer 3); a new group starts when
# the anchor is more than --group_gap_tu after the anchor of the pattern before (default: the fixed_vd time window).
# So the patterns of one muon in one superlayer (and the combinations competing with them) are one group.
# Meantimer cut (dtscint/dt/meantimer.py matches_expected): a pattern is kept if one of the formulas of its shape gives
# |D - expected| < --tolerance_ns. With --shift_ns the window is moved away from the expected value: the patterns
# kept then match by chance (background estimate).
# Plots (in <store_plots>/dt_sl_pattern_groups/):
#   <file>_groups_candidates           number of patterns per group before and after the cut
#   <file>_groups_before_vs_after      2d: patterns per group before vs after the cut
# The patterns are read in chunks of --chunk_size rows; groups across chunk borders are handled.
#################################################################

import argparse
import os
import sys
import numpy as np

import dtscint.plot.utils as plot_utils
plot_utils.setup_backend(show_plots="--show_plots" in sys.argv)
import matplotlib as mpl
import matplotlib.pyplot as plt

import dtscint.dt.meantimer as meantimer
import dtscint.dt.sl_pattern as sl_pattern
import dtscint.format.dt_sl_pattern as sl_pattern_format
import dtscint.format.timestamp as timestamp_format
import dtscint.geometry.dt_cells as dt_cells
import dtscint.rootfile.load as root_load
from dtscint.terminal.output import log

# ---------------------------------------------------------------

SUBDIR = "dt_sl_pattern_groups"
MAX_COUNT = 30   # groups with more patterns are counted in the last bin

### counts groups: number of patterns of a group before and after the cut, one superlayer at a time, chunk by chunk
class GroupCounter:

    def __init__(self, group_gap_tu):
        self.group_gap_tu = group_gap_tu
        # counts[n_before, n_after]: number of groups (n >= MAX_COUNT in the last row / column)
        self.counts = np.zeros((MAX_COUNT + 1, MAX_COUNT + 1), dtype=np.int64)
        # the open group (last group of the chunks so far) of every superlayer: anchor ts of its last pattern, n_before, n_after
        self.open_group = {}

    ### the patterns of one superlayer of one chunk, sorted by anchor time; kept: bool array (meantimer cut)
    def add(self, sl, anchor_ts, kept):
        if len(anchor_ts) == 0:
            return
        anchor_ts = anchor_ts.astype(np.int64)
        # group number of every pattern in this chunk: +1 at every gap larger than group_gap_tu
        is_new_group = np.zeros(len(anchor_ts), dtype=bool)
        is_new_group[1:] = np.diff(anchor_ts) > self.group_gap_tu
        if sl in self.open_group:
            is_new_group[0] = anchor_ts[0] - self.open_group[sl]["last_ts"] > self.group_gap_tu
        else:
            is_new_group[0] = True
        group = np.cumsum(is_new_group)   # 1, 2, ...; group 0: the open group of the earlier chunks
        n_groups = group[-1] + 1
        n_before = np.bincount(group, minlength=n_groups)
        n_after = np.bincount(group, weights=kept, minlength=n_groups).astype(np.int64)
        if sl in self.open_group:
            n_before[0] += self.open_group[sl]["n_before"]
            n_after[0] += self.open_group[sl]["n_after"]
        # all groups but the last are complete (group 0 only if it has patterns at all)
        first_complete = 0 if (sl in self.open_group or n_before[0] > 0) else 1
        for g in range(first_complete, n_groups - 1):
            if n_before[g] > 0:
                self.count(n_before[g], n_after[g])
        self.open_group[sl] = {"last_ts": anchor_ts[-1], "n_before": n_before[-1], "n_after": n_after[-1]}

    ### count the open groups at the end of the input
    def flush(self):
        for sl in self.open_group:
            self.count(self.open_group[sl]["n_before"], self.open_group[sl]["n_after"])
        self.open_group = {}

    def count(self, n_before, n_after):
        self.counts[min(n_before, MAX_COUNT), min(n_after, MAX_COUNT)] += 1

def main():
    parser = argparse.ArgumentParser(description="Groups of superlayer patterns close in time: candidates before / after the meantimer cut.")
    parser.add_argument("--patterns_file", type=str, required=True, help="input file path: sl patterns (.root) of dt_hit-to-dt_sl_pattern.py")
    parser.add_argument("--tolerance_ns", type=float, default=30, help="meantimer cut: |D - expected| < tolerance (ns, scaled per formula)")
    parser.add_argument("--shift_ns", type=float, default=0, help="move the window by this (ns) away from the expected value (chance matches)")
    parser.add_argument("--group_gap_tu", type=float, default=sl_pattern.TS_WINDOWS["fixed_vd"],
                        help="new group if the anchor is more than this (TU) after the anchor of the pattern before")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of patterns read at once")
    plot_utils.add_plot_arguments(parser)
    args = parser.parse_args()
    plot_utils.check_plot_arguments(parser, args)

    label = "sl pattern groups"
    root_load.check_input_file(args.patterns_file)
    n_patterns = root_load.number_of_rows(args.patterns_file, sl_pattern_format.TREE)
    file_name = os.path.splitext(os.path.basename(args.patterns_file))[0]
    tolerance_tu = args.tolerance_ns / timestamp_format.TU_NS
    shift_tu = args.shift_ns / timestamp_format.TU_NS
    log(f"[{label}] START \"{args.patterns_file}\" ({n_patterns:,} patterns), tolerance {args.tolerance_ns} ns, shift {args.shift_ns} ns, "
        f"group gap {args.group_gap_tu:.0f} TU")

    counter = GroupCounter(args.group_gap_tu)
    n_kept = 0
    for start in range(0, n_patterns, args.chunk_size):
        stop = min(start + args.chunk_size, n_patterns)
        patterns = root_load.read_tree(args.patterns_file, sl_pattern_format.TREE, branches=["sl", "pat_type", "ts"], start=start, stop=stop)
        kept = meantimer.matches_expected(patterns["ts"], patterns["pat_type"], tolerance_tu, shift_tu)
        n_kept += int(np.count_nonzero(kept))
        anchor_ts = patterns["ts"][:, sl_pattern.ANCHOR_LAYER]
        for sl in dt_cells.superlayers():
            of_sl = patterns["sl"] == sl
            counter.add(sl, anchor_ts[of_sl], kept[of_sl])
        log(f"[{label}] patterns {start:,} - {stop - 1:,} done")
    counter.flush()

    # summary
    counts = counter.counts
    n_groups = int(np.sum(counts))
    groups_before = np.sum(counts, axis=1)
    groups_after = np.sum(counts, axis=0)
    with_more_before = int(np.sum(groups_before[2:]))
    summary = (f"{n_patterns:,} patterns, {n_kept:,} kept ({100 * n_kept / max(n_patterns, 1):.1f}%)\n"
               f"{n_groups:,} groups\n"
               f"before: 1 pattern {100 * groups_before[1] / n_groups:.1f}%, >= 2 {100 * with_more_before / n_groups:.1f}%\n"
               f"after:  0 patterns {100 * groups_after[0] / n_groups:.1f}%, 1 {100 * groups_after[1] / n_groups:.1f}%, "
               f">= 2 {100 * np.sum(groups_after[2:]) / n_groups:.1f}%")
    log(f"[{label}] " + summary.replace("\n", " | "))
    cut_text = f"|D - expected{'' if args.shift_ns == 0 else f' - {args.shift_ns:g} ns'}| < {args.tolerance_ns:g} ns"

    # number of patterns per group, before and after
    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    values = np.arange(MAX_COUNT + 1)
    ax.step(values, groups_before, where="mid", linewidth=1.5, label="before the meantimer cut")
    ax.step(values, groups_after, where="mid", linewidth=1.5, label=f"after: {cut_text}")
    ax.set_xlabel(f"patterns per group (last bin: >= {MAX_COUNT})")
    ax.set_ylabel("groups")
    ax.set_yscale("log")
    ax.set_xlim(-0.5, MAX_COUNT + 0.5)
    ax.legend(fontsize=10)
    ax.text(0.98, 0.75, summary, transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "0.7"})
    ax.set_title(f"{file_name}: patterns per group (superlayer, gap > {args.group_gap_tu:.0f} TU)", fontsize=12)
    fig.tight_layout()
    plot_utils.save_figure(fig, f"{file_name}_groups_candidates", args, subdir=SUBDIR)

    # 2d: before vs after
    n_shown = 16
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    shown = counts[:n_shown, :n_shown].T.astype(np.float64)
    shown[shown == 0] = np.nan
    image = ax.imshow(shown, origin="lower", cmap="viridis", norm=mpl.colors.LogNorm(), aspect="auto",
                      extent=(-0.5, n_shown - 0.5, -0.5, n_shown - 0.5))
    fig.colorbar(image, ax=ax, label="groups")
    ax.set_xlabel("patterns per group before the cut")
    ax.set_ylabel(f"patterns per group after the cut")
    ax.set_title(f"{file_name}: {cut_text} (shown up to {n_shown - 1})", fontsize=12)
    fig.tight_layout()
    plot_utils.save_figure(fig, f"{file_name}_groups_before_vs_after", args, subdir=SUBDIR)

    plot_utils.show_figures(args)
    log(f"[{label}] DONE.")

if __name__ == "__main__":
    main()
