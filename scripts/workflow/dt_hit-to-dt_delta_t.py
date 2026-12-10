#################################################################
### dt hits (ROOT file, tree "dt_hit") -> time differences of consecutive hits of the same cell (tree "dt_delta_t")
# For every cell the hits are sorted by time; every hit except the first of its cell gives one row:
#   delta_t = ts(hit) - ts(previous hit of the same cell) in TU (1 TU = 25 / 32 ns),
#   the cell (sl, ly, wi, fe_id), its own up-counting idx, and the idx of the two dt hits (dt_hit_idx, prev_dt_hit_idx).
# The same file gets histograms (TH1D) of delta_t, from 0 to --hist_max_us in bins of --hist_bin_tu TU:
#   delta_t_chamber, delta_t_sl<n>, delta_t_sl<n>_ly<m>, delta_t_sl<n>_fe<connector> (e.g. delta_t_sl1_fe6A)
# Larger time differences are counted in the overflow bin of the histograms (the tree has all of them).
# The dt hits are read in chunks of --chunk_size rows, so files larger than the memory work as well.
#################################################################

import argparse
import time
import numpy as np

import dtscint.dt.delta_t as dt_delta_t
import dtscint.dt.hit as dt_hit
import dtscint.format.dt_delta_t as delta_t_format
import dtscint.format.dt_hit as dt_hit_format
import dtscint.format.timestamp as timestamp_format
import dtscint.readout.mapping as readout_mapping
import dtscint.rootfile.load as root_load
import dtscint.rootfile.save as root_save
import dtscint.rootfile.utils as root_utils
from dtscint.terminal.output import log

# ---------------------------------------------------------------

INPUT_BRANCHES = ["ts", "sl", "ly", "wi", "fe_id", "idx"]

### the histograms to fill: {name: (title, function rows -> mask of the rows which belong to it)}
def histogram_groups():
    groups = {}
    groups[delta_t_format.HIST_CHAMBER] = ("full chamber", lambda rows: np.ones(len(rows["sl"]), dtype=bool))
    cells = dt_hit.channel_table().values()
    superlayers = sorted({entry["sl"] for entry in cells})
    for sl in superlayers:
        groups[delta_t_format.hist_sl(sl)] = (f"SL {sl}", lambda rows, sl=sl: rows["sl"] == sl)
        for ly in sorted({entry["ly"] for entry in cells if entry["sl"] == sl}):
            groups[delta_t_format.hist_layer(sl, ly)] = (f"SL {sl}, layer {ly}",
                                                         lambda rows, sl=sl, ly=ly: (rows["sl"] == sl) & (rows["ly"] == ly))
        for fe_id in sorted({entry["fe_id"] for entry in cells if entry["sl"] == sl}):
            fe_name = readout_mapping.FE_IDX_LIST[fe_id]
            groups[delta_t_format.hist_fe(sl, fe_name)] = (f"SL {sl}, frontend connector {fe_name}",
                                                           lambda rows, sl=sl, fe_id=fe_id: (rows["sl"] == sl) & (rows["fe_id"] == fe_id))
    return groups

def main():
    parser = argparse.ArgumentParser(description="Time differences of consecutive dt hits of the same cell.")
    parser.add_argument("--input_file", type=str, required=True, help="input file path: dt hits (.root)")
    parser.add_argument("--output_file", type=str, required=True, help="output file path: delta_t (.root)")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of dt hits read and processed at once")
    parser.add_argument("--hist_max_us", type=float, default=10.0, help="upper end of the histograms in us (larger delta_t: overflow)")
    parser.add_argument("--hist_bin_tu", type=int, default=1, help="bin width of the histograms in TU (8 TU = 6.25 ns)")
    args = parser.parse_args()

    label = "dt hits -> delta_t"
    root_load.check_input_file(args.input_file)
    n_hits = root_load.number_of_rows(args.input_file, dt_hit_format.TREE)
    log(f"[{label}] START \"{args.input_file}\" ({n_hits:,} dt hits) -> \"{args.output_file}\", chunks of {args.chunk_size:,} rows")

    ### histograms: fixed bins in TU
    hist_max_tu = int(np.ceil(args.hist_max_us * 1e3 / timestamp_format.TU_NS / args.hist_bin_tu)) * args.hist_bin_tu
    edges = np.arange(0, hist_max_tu + args.hist_bin_tu, args.hist_bin_tu, dtype=np.float64)
    n_bins = len(edges) - 1
    groups = histogram_groups()
    counts = {name: np.zeros(n_bins, dtype=np.int64) for name in groups}
    underflow = {name: 0 for name in groups}
    overflow = {name: 0 for name in groups}
    log(f"[{label}] {len(groups)} histograms, 0 - {hist_max_tu:,} TU ({hist_max_tu * timestamp_format.TU_NS / 1e3:.1f} us), "
        f"{n_bins:,} bins of {args.hist_bin_tu} TU")

    t_start = time.perf_counter()
    calculator = dt_delta_t.DeltaTCalculator()
    chunks = root_utils.chunk_ranges(n_hits, args.chunk_size)
    with root_save.RootWriter(args.output_file) as output:
        output.create_tree(delta_t_format.TREE, delta_t_format.SCHEMA)
        for i_chunk, (start, stop) in enumerate(chunks):
            dt_hits = root_load.read_tree(args.input_file, dt_hit_format.TREE, branches=INPUT_BRANCHES, start=start, stop=stop)
            rows = calculator.add(dt_hits)
            output.append(delta_t_format.TREE, rows)

            # histograms: bin number of every row once, then counted per group
            delta = rows["delta_t"]
            inside = (delta >= 0) & (delta < hist_max_tu)
            bin_index = delta // args.hist_bin_tu
            for name, (_, select) in groups.items():
                mask = select(rows)
                counts[name] += np.bincount(bin_index[mask & inside], minlength=n_bins)
                underflow[name] += int(np.sum(mask & (delta < 0)))
                overflow[name] += int(np.sum(mask & (delta >= hist_max_tu)))
            log(f"[{label}] chunk {i_chunk + 1:,} / {len(chunks):,}: {stop - start:,} dt hits -> {len(delta):,} time differences")

        for name, (title, _) in groups.items():
            output.write_histogram(name, counts[name], edges, underflow[name], overflow[name],
                                   title=f"{title};#Delta t [TU] (1 TU = 25/32 ns);hits / {args.hist_bin_tu} TU")

    if calculator.n_negative > 0:
        log(f"[{label}] WARNING: {calculator.n_negative:,} negative time differences: hits of a cell out of time order across chunks")
    log(f"[{label}] DONE. {n_hits:,} dt hits -> {calculator.n_rows:,} time differences, {len(groups)} histograms, "
        f"took {time.perf_counter() - t_start:.1f}s")

if __name__ == "__main__":
    main()