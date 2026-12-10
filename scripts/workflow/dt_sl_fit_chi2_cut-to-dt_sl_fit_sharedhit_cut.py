#################################################################
### superlayer fits (ROOT file, tree "dt_sl_fit") -> superlayer fits without shared hits (ROOT file, tree "dt_sl_fit")
# Of fits which share at least one dt hit, only the one with the lowest chi2 / ndf is kept, hit group by hit group
# (dt/sl_fit_selection.py). Hit groups which still have more than one fit in a superlayer afterwards (fits without common
# hits) are counted, and the first ones are printed as warnings.
# Input: usually the fits after the chi2 cut (dt_sl_fit-to-dt_sl_fit_chi2_cut.py), so that bad fits do not remove good ones.
# The kept fits are written unchanged; idx stays the idx of the fit in the input file.
# The fits are read in chunks of --chunk_size rows; hit groups across chunk borders are handled.
#################################################################

import argparse
import time

import dtscint.dt.sl_fit_selection as sl_fit_selection
import dtscint.format.dt_sl_fit as sl_fit_format
import dtscint.rootfile.load as root_load
import dtscint.rootfile.save as root_save
from dtscint.terminal.output import log

# ---------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Of superlayer fits sharing a dt hit, keep only the one with the lowest chi2.")
    parser.add_argument("--input_file", type=str, required=True, help="input file path: sl fits (.root), e.g. after the chi2 cut")
    parser.add_argument("--output_file", type=str, required=True, help="output file path: sl fits without shared hits (.root)")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of fits read and processed at once")
    args = parser.parse_args()

    label = "sl fits -> shared hit cut"
    root_load.check_input_file(args.input_file)
    n_fits = root_load.number_of_rows(args.input_file, sl_fit_format.TREE)
    log(f"[{label}] START \"{args.input_file}\" ({n_fits:,} fits) -> \"{args.output_file}\", chunks of {args.chunk_size:,} rows")

    t_start = time.perf_counter()
    selection = sl_fit_selection.SharedHitSelection()
    with root_save.RootWriter(args.output_file) as output:
        output.create_tree(sl_fit_format.TREE, sl_fit_format.SCHEMA)
        for start in range(0, n_fits, args.chunk_size):
            stop = min(start + args.chunk_size, n_fits)
            fits = root_load.read_tree(args.input_file, sl_fit_format.TREE, schema=sl_fit_format.SCHEMA, start=start, stop=stop)
            output.append(sl_fit_format.TREE, selection.add(fits))
            log(f"[{label}] fits {start:,} - {stop - 1:,}: {selection.n_kept:,} kept so far")
        # the last hit group
        rest = selection.flush()
        if rest is not None:
            output.append(sl_fit_format.TREE, rest)

    if selection.n_in != n_fits:
        raise RuntimeError(f"{n_fits:,} fits in the file, but {selection.n_in:,} selected")
    n_removed = n_fits - selection.n_kept
    log(f"[{label}] DONE. {n_fits:,} fits -> {selection.n_kept:,} kept, {n_removed:,} removed ({100 * n_removed / max(n_fits, 1):.1f}%) "
        f"in {selection.n_groups_with_shared_hits:,} hit groups with shared hits, took {time.perf_counter() - t_start:.1f}s")
    if selection.n_multi_fit_groups > 0:
        log(f"[{label}] WARNING: {selection.n_multi_fit_groups:,} times a hit group has more than one fit in a superlayer "
            f"(fits without shared hits)")

if __name__ == "__main__":
    main()
