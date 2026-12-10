#################################################################
### superlayer patterns + meantimer calibration -> superlayer patterns after the meantimer cut (ROOT file, tree "dt_sl_pattern")
# The meantimer (dt/meantimer.py) of every pattern is calculated again with the calibrated peaks of its superlayer
# (dt_sl_pattern-to-dt_mt_calibration.py) instead of the nominal expected values:
#   mt_formula  = the formula of its shape with the smallest |D - peak| / formula_scale,
#   mt_residual = this residual (ns, signed).
# The patterns with |mt_residual| < --tolerance_ns are kept (--tolerance_ns 0: all patterns are kept, only mt_formula and
# mt_residual are new). All other branches stay as they are; idx stays the idx of the pattern in the input file, so the
# pattern can be found there again.
# The patterns are read in chunks of --chunk_size rows.
#################################################################

import argparse
import time
import numpy as np

import dtscint.dt.meantimer as meantimer
import dtscint.format.dt_mt_calibration as mt_calibration_format
import dtscint.format.dt_sl_pattern as sl_pattern_format
import dtscint.geometry.dt_cells as dt_cells
import dtscint.rootfile.load as root_load
import dtscint.rootfile.save as root_save
from dtscint.terminal.output import log

# ---------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Meantimer cut on the superlayer patterns, with the calibrated meantimer peaks.")
    parser.add_argument("--input_file", type=str, required=True, help="input file path: sl patterns (.root) of dt_hit-to-dt_sl_pattern.py")
    parser.add_argument("--calibration_file", type=str, required=True,
                        help="input file path: meantimer calibration (.root) of dt_sl_pattern-to-dt_mt_calibration.py")
    parser.add_argument("--output_file", type=str, required=True, help="output file path: sl patterns after the cut (.root)")
    parser.add_argument("--tolerance_ns", type=float, default=meantimer.DELTA_MT_CUT,
                        help="meantimer cut: |D - peak| / formula_scale < tolerance (ns); 0: no cut, only mt_formula / mt_residual new")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of patterns read and processed at once")
    args = parser.parse_args()

    label = "sl patterns -> meantimer cut"
    root_load.check_input_file(args.input_file)
    n_patterns = root_load.number_of_rows(args.input_file, sl_pattern_format.TREE)
    log(f"[{label}] START \"{args.input_file}\" ({n_patterns:,} patterns) -> \"{args.output_file}\", chunks of {args.chunk_size:,} rows")

    calibration = root_load.read_tree(args.calibration_file, mt_calibration_format.TREE, schema=mt_calibration_format.SCHEMA)
    peaks = meantimer.peaks_from_calibration(calibration)
    for sl in dt_cells.superlayers():
        if sl not in peaks:
            log(f"[{label}] WARNING: SL {sl} not in the calibration file \"{args.calibration_file}\", the nominal values are used")
    cut_text = "no cut" if args.tolerance_ns <= 0 else f"|mt_residual| < {args.tolerance_ns:g} ns"
    log(f"[{label}] calibration \"{args.calibration_file}\", {cut_text}")

    t_start = time.perf_counter()
    n_kept = 0
    n_changed_formula = 0
    with root_save.RootWriter(args.output_file) as output:
        output.create_tree(sl_pattern_format.TREE, sl_pattern_format.SCHEMA)
        for start in range(0, n_patterns, args.chunk_size):
            stop = min(start + args.chunk_size, n_patterns)
            patterns = root_load.read_tree(args.input_file, sl_pattern_format.TREE, schema=sl_pattern_format.SCHEMA, start=start, stop=stop)
            nominal_formula = patterns["mt_formula"].copy()
            # meantimer with the calibrated peaks, superlayer by superlayer
            for sl in dt_cells.superlayers():
                of_sl = np.flatnonzero(patterns["sl"] == sl)
                formula_index, residual = meantimer.best_formula(patterns["ts"][of_sl], patterns["pat_type"][of_sl], peaks.get(sl))
                patterns["mt_formula"][of_sl] = formula_index
                patterns["mt_residual"][of_sl] = residual
            n_changed_formula += int(np.count_nonzero(patterns["mt_formula"] != nominal_formula))
            # the cut
            if args.tolerance_ns > 0:
                kept = np.abs(patterns["mt_residual"]) < args.tolerance_ns
                for branch in patterns:
                    patterns[branch] = patterns[branch][kept]
            output.append(sl_pattern_format.TREE, patterns)
            n_kept += len(patterns["idx"])
            log(f"[{label}] patterns {start:,} - {stop - 1:,}: {n_kept:,} kept so far")

    log(f"[{label}] DONE. {n_patterns:,} patterns -> {n_kept:,} kept ({100 * n_kept / max(n_patterns, 1):.1f}%, {cut_text}), "
        f"{n_changed_formula:,} with another best formula than with the nominal values, took {time.perf_counter() - t_start:.1f}s")

if __name__ == "__main__":
    main()
