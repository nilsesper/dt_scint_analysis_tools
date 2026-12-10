#################################################################
### superlayer fits (ROOT file, tree "dt_sl_fit") -> superlayer fits after the chi2 cut (ROOT file, tree "dt_sl_fit")
# A fit is kept if a laterality is within the bounds of the fit (fit_ok = 1) and chi2 / ndf < --max_chi2_ndf
# (sl_fit.passes_chi2_cut). The kept fits are written unchanged; idx stays the idx of the fit in the input file, so the
# fit can be found there again.
# The fits are read in chunks of --chunk_size rows.
#################################################################

import argparse
import time
import numpy as np

import dtscint.dt.sl_fit as sl_fit
import dtscint.format.dt_sl_fit as sl_fit_format
import dtscint.rootfile.load as root_load
import dtscint.rootfile.save as root_save
from dtscint.terminal.output import log

# ---------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Cut on the superlayer fits: fit within the bounds and chi2 / ndf.")
    parser.add_argument("--input_file", type=str, required=True, help="input file path: sl fits (.root) of dt_sl_pattern-to-dt_sl_fit.py")
    parser.add_argument("--output_file", type=str, required=True, help="output file path: sl fits after the cut (.root)")
    parser.add_argument("--max_chi2_ndf", type=float, default=sl_fit.DEFAULT_FIT_CHI2_TOLERANCE, help="largest chi2 / ndf of a kept fit")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of fits read and processed at once")
    args = parser.parse_args()

    label = "sl fits -> chi2 cut"
    root_load.check_input_file(args.input_file)
    n_fits = root_load.number_of_rows(args.input_file, sl_fit_format.TREE)
    log(f"[{label}] START \"{args.input_file}\" ({n_fits:,} fits) -> \"{args.output_file}\", chunks of {args.chunk_size:,} rows")
    log(f"[{label}] cut: fit_ok == 1 and chi2_ndf < {args.max_chi2_ndf:g}")

    t_start = time.perf_counter()
    n_fit_ok = 0
    n_kept = 0
    with root_save.RootWriter(args.output_file) as output:
        output.create_tree(sl_fit_format.TREE, sl_fit_format.SCHEMA)
        for start in range(0, n_fits, args.chunk_size):
            stop = min(start + args.chunk_size, n_fits)
            fits = root_load.read_tree(args.input_file, sl_fit_format.TREE, schema=sl_fit_format.SCHEMA, start=start, stop=stop)
            kept = sl_fit.passes_chi2_cut(fits, args.max_chi2_ndf)
            n_fit_ok += int(np.count_nonzero(fits["fit_ok"] == 1))
            for branch in fits:
                fits[branch] = fits[branch][kept]
            output.append(sl_fit_format.TREE, fits)
            n_kept += len(fits["idx"])
            log(f"[{label}] fits {start:,} - {stop - 1:,}: {n_kept:,} kept so far")

    log(f"[{label}] DONE. {n_fits:,} fits, {n_fit_ok:,} within the bounds ({100 * n_fit_ok / max(n_fits, 1):.1f}%), "
        f"{n_kept:,} also with chi2_ndf < {args.max_chi2_ndf:g} ({100 * n_kept / max(n_fits, 1):.1f}%), "
        f"took {time.perf_counter() - t_start:.1f}s")

if __name__ == "__main__":
    main()

