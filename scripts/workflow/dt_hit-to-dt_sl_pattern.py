#################################################################
### dt hits (ROOT file, tree "dt_hit", sorted by time) -> superlayer patterns (ROOT file, tree "dt_sl_pattern")
# A pattern: 4 dt hits, one in each layer of one superlayer, in the cells of a pattern shape and close in time
# (dt/sl_pattern.py). Before the search, the dead time cut removes hits shortly after a hit of the same cell
# (dt/dead_time.py). Every pattern keeps the idx of its 4 dt hits (dt_hit_idx), so the hits can be found again.
# The dt hits are read in chunks of --chunk_size rows; the result does not depend on the chunk size.
#################################################################

import argparse
import time

import dtscint.dt.dead_time as dead_time
import dtscint.dt.sl_pattern as sl_pattern
import dtscint.format.dt_hit as dt_hit_format
import dtscint.format.dt_sl_pattern as sl_pattern_format
import dtscint.rootfile.load as root_load
import dtscint.rootfile.save as root_save
from dtscint.terminal.output import log

# ---------------------------------------------------------------

# branches of the dt hits which are needed
INPUT_BRANCHES = ["ts", "sl", "ly", "wi", "idx"]

def main():
    parser = argparse.ArgumentParser(description="Find superlayer hit patterns in dt hits.")
    parser.add_argument("--input_file", type=str, required=True, help="input file path: dt hits (.root) of root-to-dt_hit.py")
    parser.add_argument("--output_file", type=str, required=True, help="output file path: sl patterns (.root)")
    parser.add_argument("--ts_window", type=str, choices=list(sl_pattern.TS_WINDOWS.keys()), default="fixed_vd", # free_vd
                        help="largest time difference between the hits of a pattern: \"free_vd\" = wide window for fits with free "
                             "drift velocity, \"fixed_vd\" = for fits with the nominal drift velocity (dt/drift.py)")
    parser.add_argument("--dead_time_tu", type=int, default=50, # 600   # make 50 TDC units ~ 40 ns dead time
                        help="dead time of a cell after a hit (TU, 1 TU = 25/32 ns); 0: no dead time cut")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of dt hits read and processed at once")
    args = parser.parse_args()

    label = "dt hits -> sl patterns"
    root_load.check_input_file(args.input_file)
    n_rows = root_load.number_of_rows(args.input_file, dt_hit_format.TREE)
    ts_window = sl_pattern.TS_WINDOWS[args.ts_window]
    log(f"[{label}] START \"{args.input_file}\" ({n_rows:,} dt hits) -> \"{args.output_file}\", chunks of {args.chunk_size:,} rows")
    log(f"[{label}] time window {args.ts_window}: {ts_window:.1f} TU, dead time {args.dead_time_tu} TU, "
        f"{len(sl_pattern.SHAPES)} pattern shapes")

    t_start = time.perf_counter()
    cut = dead_time.DeadTimeCut(args.dead_time_tu)
    finder = sl_pattern.PatternFinder(ts_window)
    n_chunks = (n_rows + args.chunk_size - 1) // args.chunk_size
    with root_save.RootWriter(args.output_file) as output:
        output.create_tree(sl_pattern_format.TREE, sl_pattern_format.SCHEMA)
        for i_chunk in range(n_chunks):
            start = i_chunk * args.chunk_size
            stop = min(start + args.chunk_size, n_rows)
            dt_hits = root_load.read_tree(args.input_file, dt_hit_format.TREE, branches=INPUT_BRANCHES, start=start, stop=stop)
            kept_hits = cut.add(dt_hits)
            patterns = finder.add(kept_hits)
            output.append(sl_pattern_format.TREE, patterns)
            log(f"[{label}] chunk {i_chunk + 1:,} / {n_chunks:,}: {stop - start:,} dt hits, {len(kept_hits['ts']):,} after the dead time "
                f"cut -> {len(patterns['idx']):,} patterns")
        # the patterns of the last hits
        patterns = finder.flush()
        output.append(sl_pattern_format.TREE, patterns)

    log(f"[{label}] DONE. {cut.n_in:,} dt hits, {cut.n_kept:,} after the dead time cut ({100 * cut.n_kept / max(cut.n_in, 1):.1f}%) "
        f"-> {finder.n_patterns:,} patterns, took {time.perf_counter() - t_start:.1f}s")
    if finder.n_skipped > 0:
        log(f"[{label}] WARNING: {finder.n_skipped:,} times a layer 3 hit and a shape gave no pattern because a cell had more than "
            f"{sl_pattern.MAX_CANDIDATES_PER_CELL} hits within the time window (very noisy cell?)")

if __name__ == "__main__":
    main()

