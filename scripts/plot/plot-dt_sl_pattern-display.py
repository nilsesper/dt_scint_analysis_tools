#################################################################
### event display of superlayer patterns (dt_hit-to-dt_sl_pattern.py) with the dt hits around them
# For every chosen pattern one plot (in <store_plots>/dt_sl_pattern_display/): the cells of the superlayer with all dt
# hits within --window_tu around the pattern, the competing patterns (sharing hits with it), and the hits against time
# (dtscint/plot/sl_pattern_display.py).
# Choice of the patterns:
#   --pattern_idx 12 345 ...         these patterns
#   otherwise --n_random patterns at random (--seed), only of --sl / --pat_type if given,
#   only with at least --min_competitors competing patterns if given.
# Only the rows around a pattern are read (the dt hit and pattern files are sorted by time), so this is fast for
# large files as well.
#################################################################

import argparse
import os
import sys
import numpy as np

import dtscint.plot.utils as plot_utils
plot_utils.setup_backend(show_plots="--show_plots" in sys.argv)
import matplotlib.pyplot as plt

import dtscint.dt.meantimer as meantimer
import dtscint.dt.sl_pattern as sl_pattern
import dtscint.format.dt_hit as dt_hit_format
import dtscint.format.dt_sl_pattern as sl_pattern_format
import dtscint.format.timestamp as timestamp_format
import dtscint.plot.dt_sl_pattern as dt_sl_pattern_plot
import dtscint.rootfile.load as root_load
from dtscint.terminal.output import log

# ---------------------------------------------------------------

SUBDIR = "dt_sl_pattern_display"
PATTERN_ROWS_AROUND = 300       # pattern rows read around a pattern to find its competitors
HIT_ROWS_AROUND = 2000          # dt hit rows read around a pattern (more if the time window is not covered)
MAX_TRIES_PER_PATTERN = 200     # random choice with --min_competitors: patterns tried per pattern wanted

### one pattern (row of the pattern file) as a dict
def read_pattern(patterns_file, row):
    rows = root_load.read_tree(patterns_file, sl_pattern_format.TREE, start=row, stop=row + 1)
    return pattern_of_row(rows, 0)

def pattern_of_row(rows, i):
    pattern = {}
    for branch in rows:
        pattern[branch] = rows[branch][i]
    pattern["sl"] = int(pattern["sl"])
    pattern["pat_type"] = int(pattern["pat_type"])
    pattern["idx"] = int(pattern["idx"])
    return pattern

### the patterns which share at least one dt hit with the pattern (the pattern file is sorted by the anchor, so they
# are in the rows around it), sorted by idx
def competitors_of(patterns_file, pattern, n_patterns):
    start = max(pattern["idx"] - PATTERN_ROWS_AROUND, 0)
    stop = min(pattern["idx"] + PATTERN_ROWS_AROUND + 1, n_patterns)
    rows = root_load.read_tree(patterns_file, sl_pattern_format.TREE, start=start, stop=stop)
    own_hits = set(int(idx) for idx in pattern["dt_hit_idx"])
    competitors = []
    for i in range(len(rows["idx"])):
        if int(rows["idx"][i]) == pattern["idx"] or int(rows["sl"][i]) != pattern["sl"]:
            continue
        if len(own_hits & set(int(idx) for idx in rows["dt_hit_idx"][i])) > 0:
            competitors.append(pattern_of_row(rows, i))
    return competitors

### the dt hits of the superlayer of the pattern within window_tu around the pattern (dt hit file: idx = row, sorted by time)
def hits_around(hits_file, pattern, window_tu, n_hits):
    ts_low = int(np.amin(pattern["ts"])) - window_tu
    ts_high = int(np.amax(pattern["ts"])) + window_tu
    rows_around = HIT_ROWS_AROUND
    while True:
        start = max(int(np.amin(pattern["dt_hit_idx"])) - rows_around, 0)
        stop = min(int(np.amax(pattern["dt_hit_idx"])) + rows_around + 1, n_hits)
        hits = root_load.read_tree(hits_file, dt_hit_format.TREE, branches=["ts", "sl", "ly", "wi", "idx"], start=start, stop=stop)
        covers_low = start == 0 or hits["ts"][0] < ts_low
        covers_high = stop == n_hits or hits["ts"][-1] > ts_high
        if covers_low and covers_high:
            break
        rows_around *= 4  # high rate: read more rows
    keep = (hits["sl"] == pattern["sl"]) & (hits["ts"] >= ts_low) & (hits["ts"] <= ts_high)
    selected = {}
    for branch in hits:
        selected[branch] = hits[branch][keep]
    return selected

### rows of the patterns to draw
def choose_patterns(args, n_patterns):
    if args.pattern_idx is not None:
        for idx in args.pattern_idx:
            if idx < 0 or idx >= n_patterns:
                raise ValueError(f"Pattern idx {idx} not in the file (0 - {n_patterns - 1})")
        return list(args.pattern_idx)
    selection = root_load.read_tree(args.patterns_file, sl_pattern_format.TREE, branches=["sl", "pat_type"])
    allowed = np.ones(n_patterns, dtype=bool)
    if args.sl is not None:
        allowed &= selection["sl"] == args.sl
    if args.pat_type is not None:
        allowed &= selection["pat_type"] == args.pat_type
    candidates = np.flatnonzero(allowed)
    if len(candidates) == 0:
        raise RuntimeError("No pattern with the chosen --sl / --pat_type")
    rng = np.random.default_rng(args.seed)
    if args.min_competitors <= 0:
        return sorted(rng.choice(candidates, size=min(args.n_random, len(candidates)), replace=False).tolist())
    # with --min_competitors: try random patterns until enough are found
    chosen = []
    for row in rng.choice(candidates, size=min(args.n_random * MAX_TRIES_PER_PATTERN, len(candidates)), replace=False):
        pattern = read_pattern(args.patterns_file, int(row))
        if len(competitors_of(args.patterns_file, pattern, n_patterns)) >= args.min_competitors:
            chosen.append(int(row))
            if len(chosen) == args.n_random:
                break
    if len(chosen) < args.n_random:
        log(f"only {len(chosen)} patterns with at least {args.min_competitors} competitors found")
    return sorted(chosen)

def main():
    parser = argparse.ArgumentParser(description="Event display of superlayer patterns with the dt hits around them.")
    parser.add_argument("--patterns_file", type=str, required=True, help="input file path: sl patterns (.root) of dt_hit-to-dt_sl_pattern.py")
    parser.add_argument("--hits_file", type=str, required=True, help="input file path: the dt hits (.root) the patterns were made of")
    parser.add_argument("--pattern_idx", type=int, nargs="+", default=None, help="idx of the patterns to draw")
    parser.add_argument("--n_random", type=int, default=5, help="number of patterns chosen at random (without --pattern_idx)")
    parser.add_argument("--seed", type=int, default=1, help="seed of the random choice")
    parser.add_argument("--sl", type=int, default=None, help="random choice: only patterns of this superlayer")
    parser.add_argument("--pat_type", type=int, default=None,
                        help="random choice: only patterns of this shape (" + ", ".join(f"{i} = {s['name']}" for i, s in enumerate(sl_pattern.SHAPES)) + ")")
    parser.add_argument("--min_competitors", type=int, default=0, help="random choice: only patterns with at least this number of competing patterns")
    parser.add_argument("--window_tu", type=int, default=1500, help="dt hits drawn: this time (TU) before the first and after the last hit of the pattern")
    parser.add_argument("--n_wires_around", type=int, default=4, help="wires drawn on each side of the anchor wire")
    plot_utils.add_plot_arguments(parser)
    args = parser.parse_args()
    plot_utils.check_plot_arguments(parser, args)

    label = "sl pattern display"
    root_load.check_input_file(args.patterns_file)
    root_load.check_input_file(args.hits_file)
    n_patterns = root_load.number_of_rows(args.patterns_file, sl_pattern_format.TREE)
    n_hits = root_load.number_of_rows(args.hits_file, dt_hit_format.TREE)
    file_name = os.path.splitext(os.path.basename(args.patterns_file))[0]
    log(f"[{label}] START \"{args.patterns_file}\" ({n_patterns:,} patterns), dt hits \"{args.hits_file}\" ({n_hits:,})")

    for row in choose_patterns(args, n_patterns):
        pattern = read_pattern(args.patterns_file, row)
        competitors = competitors_of(args.patterns_file, pattern, n_patterns)
        hits = hits_around(args.hits_file, pattern, args.window_tu, n_hits)
        fig, (ax_cells, ax_time) = plt.subplots(2, 1, figsize=(14, 8.5), layout="constrained", gridspec_kw={"height_ratios": [1, 1.4]})
        mappable = dt_sl_pattern_plot.draw_pattern(ax_cells, ax_time, pattern, hits, competitors, sl_pattern.TS_WINDOW_TU,
                                        args.n_wires_around)
        fig.colorbar(mappable, ax=[ax_cells, ax_time], location="bottom", shrink=0.5, aspect=40, label="ts - ts(anchor) [ns]")
        shown = "" if len(competitors) <= dt_sl_pattern_plot.MAX_COMPETITORS_DRAWN else f", {dt_sl_pattern_plot.MAX_COMPETITORS_DRAWN} drawn"
        ts_anchor = int(pattern["ts"][sl_pattern.ANCHOR_LAYER])
        formula = meantimer.MEANTIMER_FORMULAS[sl_pattern.SHAPES[pattern["pat_type"]]["name"]][int(pattern["mt_formula"])]
        fig.suptitle(f"{file_name}: {dt_sl_pattern_plot.pattern_label(pattern)}, SL {pattern['sl']}, hit group {int(pattern['group_idx'])}, "
                     f"{len(competitors)} competing patterns{shown}\n"
                     f"anchor ts = {ts_anchor:,} TU ({ts_anchor * timestamp_format.TU_S:.6f} s), "
                     f"{len(hits['ts'])} dt hits within {args.window_tu} TU, "
                     f"meantimer: {formula['lateralities']} residual {pattern['mt_residual']:.1f} ns", fontsize=11)
        plot_utils.save_figure(fig, f"{file_name}_pattern_{pattern['idx']}", args, subdir=SUBDIR)
        log(f"[{label}] {dt_sl_pattern_plot.pattern_label(pattern)}: SL {pattern['sl']}, {len(competitors)} competitors, {len(hits['ts'])} hits")

    plot_utils.show_figures(args)
    log(f"[{label}] DONE.")

if __name__ == "__main__":
    main()
