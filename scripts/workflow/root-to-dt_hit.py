#################################################################
### dumpfile hits (ROOT file, tree "dumpfile_hit") -> dt hits (ROOT file, tree "dt_hit")
# Keeps the dumpfile hits of the dt chamber: readout channel (ro_ch) of an OBDT board in readout/dt_mapping.py and a
# channel (ch) connected to a cell of geometry/dt_chamber.py. Every dt hit gets its cell (sl, ly, wi), the mapping keys
# (conn_id, fe_id, ch_id) and the idx of its dumpfile hit (dumpfile_hit_idx).
# The dt hits are written sorted by time (ts; hits with the same ts in the order of the dumpfile). The input is read in
# chunks of --chunk_size rows and sorted with format/timestamp.py TimestampSorter, so files larger than the memory work as
# well, and the result does not depend on the chunk size. After sorting, every dt hit gets its idx = row number in the
# output file, so the idx order is the time order.
# The input file is read in chunks of --chunk_size rows, so files larger than the memory work as well.
#################################################################

import argparse
import time

import dtscint.dt.hit as hit
import dtscint.format.dt_hit as dt_hit_format
import dtscint.format.dumpfile_hit as dumpfile_format
import dtscint.format.timestamp as timestamp_format
import dtscint.rootfile.load as root_load
import dtscint.rootfile.save as root_save
from dtscint.terminal.output import log

# ---------------------------------------------------------------

# branches of the dumpfile hits which are needed
INPUT_BRANCHES = ["ts", "ro_ch", "ch", "idx"]

def main():
    parser = argparse.ArgumentParser(description="Select the dt hits from a ROOT file of dumpfile hits.")
    parser.add_argument("--input_file", type=str, required=True, help="input file path: dumpfile hits (.root)")
    parser.add_argument("--output_file", type=str, required=True, help="output file path: dt hits (.root)")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of dumpfile hits read and processed at once")
    args = parser.parse_args()

    label = "dumpfile hits -> dt hits"
    root_load.check_input_file(args.input_file)
    n_rows = root_load.number_of_rows(args.input_file, dumpfile_format.TREE)
    log(f"[{label}] START \"{args.input_file}\" ({n_rows:,} dumpfile hits) -> \"{args.output_file}\", chunks of {args.chunk_size:,} rows")

    channels = hit.channel_table()
    log(f"[{label}] readout mapping: {len(channels):,} OBDT channels connected to a cell")

    t_start = time.perf_counter()
    sorter = timestamp_format.TimestampSorter()
    n_selected = 0  # dt hits found
    n_dt_hits = 0   # dt hits written (sorted)
    n_chunks = (n_rows + args.chunk_size - 1) // args.chunk_size
    with root_save.RootWriter(args.output_file) as output:
        output.create_tree(dt_hit_format.TREE, dt_hit_format.SCHEMA)
        for i_chunk in range(n_chunks):
            start = i_chunk * args.chunk_size
            stop = min(start + args.chunk_size, n_rows)
            dumpfile_hits = root_load.read_tree(args.input_file, dumpfile_format.TREE, branches=INPUT_BRANCHES, start=start, stop=stop)
            dt_hits = hit.dt_hits_from_dumpfile_hits(dumpfile_hits, channels)
            n_selected += len(dt_hits["ts"])
            # the dt hits which are final (sorted), with their idx
            _sorted_dt_hits = sorter.add(dt_hits)
            sorted_hits = hit.with_idx(_sorted_dt_hits, n_dt_hits)
            output.append(dt_hit_format.TREE, sorted_hits)
            n_dt_hits += len(sorted_hits["idx"])
            log(f"[{label}] chunk {i_chunk + 1:,} / {n_chunks:,}: {stop - start:,} dumpfile hits -> {len(dt_hits['ts']):,} dt hits "
                f"({100 * len(dt_hits['ts']) / max(stop - start, 1):.1f}%), {len(sorted_hits['idx']):,} written sorted")
        # the rest at the end
        rest = sorter.flush()
        if rest is not None:
            rest = hit.with_idx(rest, n_dt_hits)
            output.append(dt_hit_format.TREE, rest)
            n_dt_hits += len(rest["idx"])
    if n_dt_hits != n_selected:
        raise RuntimeError(f"{n_selected:,} dt hits found, but {n_dt_hits:,} written (error in the sorting)")

    if n_dt_hits == 0:
        raise RuntimeError(f"No dt hits found in {args.input_file}: check the readout channels (ro_ch) in readout/dt_mapping.py")
    log(f"[{label}] DONE. {n_rows:,} dumpfile hits -> {n_dt_hits:,} dt hits ({100 * n_dt_hits / max(n_rows, 1):.1f}%), "
        f"took {time.perf_counter() - t_start:.1f}s")

if __name__ == "__main__":
    main()
