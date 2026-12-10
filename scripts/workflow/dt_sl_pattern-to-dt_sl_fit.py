#################################################################
### superlayer patterns (ROOT file, tree "dt_sl_pattern") -> superlayer fits (ROOT file, tree "dt_sl_fit")
# Every pattern gets a straight track fitted to its 4 hits with a fixed drift velocity, for every laterality of its
# shape; the best laterality is kept (dt/sl_fit.py). One row per pattern, also for the patterns without a fit within the
# bounds (fit_ok = 0), so that the cuts can be chosen later. The input can be the pattern file of dt_hit-to-dt_sl_pattern.py
# or of the meantimer cut (dt_sl_pattern-to-dt_sl_pattern_mt_cut.py); dt_sl_pattern_idx is the idx of the pattern there.
# The patterns are read in chunks of --chunk_size rows.
#################################################################

import argparse
import time
import numpy as np

import dtscint.dt.drift as drift
import dtscint.dt.sl_fit as sl_fit
import dtscint.format.dt_sl_fit as sl_fit_format
import dtscint.format.dt_sl_pattern as sl_pattern_format
import dtscint.format.timestamp as timestamp_format
import dtscint.rootfile.load as root_load
import dtscint.rootfile.save as root_save
from dtscint.terminal.output import log

# ---------------------------------------------------------------

# branches of the patterns which are needed
INPUT_BRANCHES = ["sl", "pat_type", "wi", "ts", "idx", "dt_hit_idx", "group_idx"]

def main():
    parser = argparse.ArgumentParser(description="Fit a straight track to every superlayer pattern.")
    parser.add_argument("--input_file", type=str, required=True, help="input file path: sl patterns (.root)")
    parser.add_argument("--output_file", type=str, required=True, help="output file path: sl fits (.root)")
    parser.add_argument("--drift_velocity", type=float, default=drift.DRIFT_VELOCITY_UM_PER_NS, help="drift velocity (um/ns)")
    parser.add_argument("--ts_error_ns", type=float, default=5.0,
                        help="uncertainty of every timestamp (ns): digitization, timing calibration and the drift assumptions")
    parser.add_argument("--t0_tolerance_ns", type=float, default=sl_fit.DEFAULT_ERR_TS,
                        help="margin of the bound max(ts) - t_max <= t0 <= min(ts) of the fit (ns)")
    parser.add_argument("--x0_tolerance_mm", type=float, default=sl_fit.DEFAULT_X0_TOLERANCE,
                        help="margin of the bound 0 <= distance of x0 from the layer 3 wire <= 21 mm of the fit (mm)")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of patterns read and processed at once")
    args = parser.parse_args()

    label = "sl patterns -> sl fits"
    root_load.check_input_file(args.input_file)
    n_patterns = root_load.number_of_rows(args.input_file, sl_pattern_format.TREE)
    log(f"[{label}] START \"{args.input_file}\" ({n_patterns:,} patterns) -> \"{args.output_file}\", chunks of {args.chunk_size:,} rows")
    t_max_ns = drift.max_drift_time_tu(args.drift_velocity) * timestamp_format.TU_NS
    log(f"[{label}] drift velocity {args.drift_velocity} um/ns (largest drift time {t_max_ns:.1f} ns), "
        f"timestamp uncertainty {args.ts_error_ns} ns, tolerances t0 {args.t0_tolerance_ns} ns, x0 {args.x0_tolerance_mm} mm")

    ts_error_tu = args.ts_error_ns / timestamp_format.TU_NS
    t0_tolerance_tu = args.t0_tolerance_ns / timestamp_format.TU_NS
    t_start = time.perf_counter()
    n_fits = 0
    n_ok = 0
    with root_save.RootWriter(args.output_file) as output:
        output.create_tree(sl_fit_format.TREE, sl_fit_format.SCHEMA)
        for start in range(0, n_patterns, args.chunk_size):
            stop = min(start + args.chunk_size, n_patterns)
            patterns = root_load.read_tree(args.input_file, sl_pattern_format.TREE, branches=INPUT_BRANCHES, start=start, stop=stop)
            fits = sl_fit.fit_patterns(patterns, args.drift_velocity, ts_error_tu, t0_tolerance_tu, args.x0_tolerance_mm)
            fits["idx"] = np.arange(n_fits, n_fits + len(fits["sl"]))
            output.append(sl_fit_format.TREE, fits)
            n_fits += len(fits["sl"])
            n_ok += int(np.sum(fits["fit_ok"]))
            log(f"[{label}] patterns {start:,} - {stop - 1:,}: {n_ok:,} of {n_fits:,} fits within the bounds so far")

    log(f"[{label}] DONE. {n_patterns:,} patterns -> {n_ok:,} fits within the bounds ({100 * n_ok / max(n_patterns, 1):.1f}%), "
        f"took {time.perf_counter() - t_start:.1f}s")

if __name__ == "__main__":
    main()
