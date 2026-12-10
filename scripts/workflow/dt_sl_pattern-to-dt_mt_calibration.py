#################################################################
### superlayer patterns (ROOT file, tree "dt_sl_pattern") -> meantimer calibration (ROOT file, tree "dt_mt_calibration")
# For every superlayer, pattern shape and meantimer formula (dt/meantimer.py), D = MT_A - MT_B of all patterns of the
# shape is histogrammed, and the peak near the nominal expected value is fitted (gaussian on a linear background,
# meantimer.fit_peak). For the formulas with expected_t_max != 0 the effective maximum drift time
# T_max = peak / expected_t_max and the drift velocity 21 mm / T_max are printed as well.
# A formula whose fit fails keeps its nominal value (fit_ok = 0, with a warning).
# The patterns are read in chunks of --chunk_size rows.
#################################################################

import argparse
import time
import numpy as np

import dtscint.dt.drift as drift
import dtscint.dt.meantimer as meantimer
import dtscint.dt.sl_pattern_shapes as sl_pattern_shapes
import dtscint.format.dt_mt_calibration as mt_calibration_format
import dtscint.format.dt_sl_pattern as sl_pattern_format
import dtscint.format.timestamp as timestamp_format
import dtscint.geometry.dt_cells as dt_cells
import dtscint.histogram.hist1d as hist1d
import dtscint.rootfile.load as root_load
import dtscint.rootfile.save as root_save
from dtscint.terminal.output import log

# ---------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Fit the meantimer peaks of the superlayer patterns (calibration of the meantimer cut).")
    parser.add_argument("--input_file", type=str, required=True, help="input file path: sl patterns (.root) of dt_hit-to-dt_sl_pattern.py")
    parser.add_argument("--output_file", type=str, required=True, help="output file path: meantimer calibration (.root)")
    parser.add_argument("--range_tu", type=int, default=3200, help="histogram range: -range_tu ... +range_tu (TU)")
    parser.add_argument("--bin_tu", type=int, default=2, help="bin width (TU)")
    parser.add_argument("--search_ns", type=float, default=100, help="the peak is searched within this distance of the nominal value (ns)")
    parser.add_argument("--fit_ns", type=float, default=60, help="the fit uses the bins within this distance of the highest bin (ns)")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of patterns read at once")
    args = parser.parse_args()

    label = "sl patterns -> meantimer calibration"
    root_load.check_input_file(args.input_file)
    n_patterns = root_load.number_of_rows(args.input_file, sl_pattern_format.TREE)
    log(f"[{label}] START \"{args.input_file}\" ({n_patterns:,} patterns) -> \"{args.output_file}\", chunks of {args.chunk_size:,} rows")

    # bin edges in TU, at half-integer values (D is a whole number of TU)
    edges = np.arange(-args.range_tu, args.range_tu + args.bin_tu, args.bin_tu, dtype=np.float64) - 0.5
    centers = hist1d.centers_from_edges(edges)
    # histograms[sl][pat_type][k]: formula k of the shape; n_of_shape[sl][pat_type]: number of patterns
    histograms = {}
    n_of_shape = {}
    for sl in dt_cells.superlayers():
        histograms[sl] = {}
        n_of_shape[sl] = {}
        for pat_type, shape in enumerate(sl_pattern_shapes.SHAPES):
            histograms[sl][pat_type] = []
            for formula in meantimer.MEANTIMER_FORMULAS[shape["name"]]:
                histograms[sl][pat_type].append(hist1d.Histogram(edges))
            n_of_shape[sl][pat_type] = 0

    t_start = time.perf_counter()
    for start in range(0, n_patterns, args.chunk_size):
        stop = min(start + args.chunk_size, n_patterns)
        patterns = root_load.read_tree(args.input_file, sl_pattern_format.TREE, branches=["sl", "pat_type", "ts"], start=start, stop=stop)
        for sl in dt_cells.superlayers():
            for pat_type, shape in enumerate(sl_pattern_shapes.SHAPES):
                selected = (patterns["sl"] == sl) & (patterns["pat_type"] == pat_type)
                ts = patterns["ts"][selected]
                n_of_shape[sl][pat_type] += len(ts)
                for formula, histogram in zip(meantimer.MEANTIMER_FORMULAS[shape["name"]], histograms[sl][pat_type]):
                    histogram.fill(meantimer.meantimer_difference(ts, formula))
        log(f"[{label}] patterns {start:,} - {stop - 1:,} done")

    # fit of every peak
    search_tu = args.search_ns / timestamp_format.TU_NS
    fit_tu = args.fit_ns / timestamp_format.TU_NS
    columns = {}
    for branch in mt_calibration_format.SCHEMA:
        columns[branch] = []
    n_failed = 0
    for sl in dt_cells.superlayers():
        for pat_type, shape in enumerate(sl_pattern_shapes.SHAPES):
            for k, formula in enumerate(meantimer.MEANTIMER_FORMULAS[shape["name"]]):
                nominal_tu = meantimer.expected_value(formula)
                counts = histograms[sl][pat_type][k].counts
                peak_tu, sigma_tu, n_in_fit, ok = meantimer.fit_peak(centers, counts, nominal_tu, search_tu, fit_tu)
                if not ok:
                    peak_tu = nominal_tu
                    n_failed += 1
                columns["sl"].append(sl)
                columns["pat_type"].append(pat_type)
                columns["formula"].append(k)
                columns["nominal_tu"].append(nominal_tu)
                columns["peak_tu"].append(peak_tu)
                columns["sigma_tu"].append(sigma_tu)
                columns["fit_ok"].append(1 if ok else 0)
                columns["n_patterns"].append(n_of_shape[sl][pat_type])
                columns["n_in_fit"].append(n_in_fit)

                text = (f"[{label}] SL {sl}, shape {shape['name']}, {formula['lateralities']}: nominal {nominal_tu * timestamp_format.TU_NS:+7.1f} ns, ")
                if not ok:
                    log(text + f"WARNING: fit failed ({n_in_fit:,} entries in the fit window), the nominal value is used")
                    continue
                text += (f"peak {peak_tu * timestamp_format.TU_NS:+7.1f} ns (shift {(peak_tu - nominal_tu) * timestamp_format.TU_NS:+5.1f} ns), "
                         f"sigma {sigma_tu * timestamp_format.TU_NS:5.1f} ns")
                if formula["expected_t_max"] != 0:
                    t_max_ns = peak_tu * timestamp_format.TU_NS / formula["expected_t_max"]
                    v_drift = drift.MAX_DRIFT_DISTANCE_MM * 1e3 / t_max_ns
                    text += f", T_max {t_max_ns:.1f} ns, v_drift {v_drift:.2f} um/ns"
                log(text)

    data = {}
    for branch in columns:
        data[branch] = np.array(columns[branch])
    root_save.write_tree(args.output_file, mt_calibration_format.TREE, data, mt_calibration_format.SCHEMA)
    log(f"[{label}] DONE. {len(data['sl'])} peaks fitted, {n_failed} failed (nominal value used), "
        f"took {time.perf_counter() - t_start:.1f}s")

if __name__ == "__main__":
    main()
