#################################################################
### dumpfile hits (ROOT file, tree "dumpfile_hit") -> dt hits (ROOT file, tree "dt_hit")
# Keeps the dumpfile hits of the dt chamber: readout channel (ro_ch) of an OBDT board in readout/mapping.py and a
# channel (ch) connected to a cell of geometry/hardware.py. Every dt hit gets its cell (sl, ly, wi), the mapping keys
# (conn_id, fe_id, ch_id) and the idx of its dumpfile hit (dumpfile_hit_idx).
# The dt hits are written sorted by time (ts; hits with the same ts in the order of the dumpfile). The input is read in
# chunks of --chunk_size rows and sorted with format/timestamp.py TimestampSorter, so files larger than the memory work as
# well, and the result does not depend on the chunk size. The sorted dt hits then go through
#   - the dead time cut (dt/dead_time.py): a hit less than --dead_time_tu after the hit before in the same cell is
#     removed (only the spurious hits right after a hit; the later secondary hits stay),
#   - the hit groups (dt/hit_group.py): group_idx, a new group after a gap > HIT_GROUP_GAP_TU (format/dt_hit.py) in the chamber,
# and every dt hit gets its idx = row number in the output file, so the idx order is the time order.
#################################################################

import argparse
import time

import dtscint.dt.dead_time as dead_time
import dtscint.dt.hit as hit
import dtscint.dt.hit_group as hit_group
import dtscint.format.dt_hit as dt_hit_format
import dtscint.format.dumpfile_hit as dumpfile_format
import dtscint.format.timestamp as timestamp_format
import dtscint.rootfile.load as root_load
import dtscint.rootfile.save as root_save
from dtscint.terminal.output import log

# ---------------------------------------------------------------

# branches of the dumpfile hits which are needed
INPUT_BRANCHES = ["ts", "ro_ch", "ch", "idx"]

### dt hits sorted by time -> dead time cut, hit groups, idx (first_idx, first_idx + 1, ...) -> output file
# returns the number of dt hits written
def write_sorted_hits(sorted_hits, first_idx, cut, grouper, output):
    kept_hits = cut.add(sorted_hits)
    kept_hits["group_idx"] = grouper.add(kept_hits["ts"])
    final_hits = hit.with_idx(kept_hits, first_idx)
    output.append(dt_hit_format.TREE, final_hits)
    return len(final_hits["idx"])

def main():
    parser = argparse.ArgumentParser(description="Select the dt hits from a ROOT file of dumpfile hits.")
    parser.add_argument("--input_file", type=str, required=True, help="input file path: dumpfile hits (.root)")
    parser.add_argument("--output_file", type=str, required=True, help="output file path: dt hits (.root)")
    parser.add_argument("--dead_time_tu", type=int, default=dead_time.DT_HIT_DEAD_TIME,
                        help="dead time of a cell after a hit (TU, 1 TU = 25/32 ns; 64 TU = 50 ns); 0: no dead time cut")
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
    cut = dead_time.DeadTimeCut(args.dead_time_tu)
    grouper = hit_group.HitGrouper(dt_hit_format.HIT_GROUP_GAP_TU)
    n_selected = 0  # dt hits found
    n_dt_hits = 0   # dt hits written (sorted, after the dead time cut)
    n_chunks = (n_rows + args.chunk_size - 1) // args.chunk_size
    with root_save.RootWriter(args.output_file) as output:
        output.create_tree(dt_hit_format.TREE, dt_hit_format.SCHEMA)
        for i_chunk in range(n_chunks):
            start = i_chunk * args.chunk_size
            stop = min(start + args.chunk_size, n_rows)
            dumpfile_hits = root_load.read_tree(args.input_file, dumpfile_format.TREE, branches=INPUT_BRANCHES, start=start, stop=stop)
            dt_hits = hit.dt_hits_from_dumpfile_hits(dumpfile_hits, channels)
            n_selected += len(dt_hits["ts"])
            # the dt hits which are final (sorted)
            n_written = write_sorted_hits(sorter.add(dt_hits), n_dt_hits, cut, grouper, output)
            n_dt_hits += n_written
            log(f"[{label}] chunk {i_chunk + 1:,} / {n_chunks:,}: {stop - start:,} dumpfile hits -> {len(dt_hits['ts']):,} dt hits "
                f"({100 * len(dt_hits['ts']) / max(stop - start, 1):.1f}%), {n_written:,} written (sorted, after the dead time cut)")
        # the rest at the end
        rest = sorter.flush()
        if rest is not None:
            n_dt_hits += write_sorted_hits(rest, n_dt_hits, cut, grouper, output)
    if sorter.n_out != n_selected or cut.n_kept != n_dt_hits:
        raise RuntimeError(f"{n_selected:,} dt hits found, {sorter.n_out:,} sorted, {cut.n_kept:,} after the dead time cut, "
                           f"but {n_dt_hits:,} written (error in the sorting)")

    if n_dt_hits == 0:
        raise RuntimeError(f"No dt hits found in {args.input_file}: check the readout channels (ro_ch) in readout/dt_mapping.py")
    log(f"[{label}] DONE. {n_rows:,} dumpfile hits -> {n_selected:,} dt hits, {n_dt_hits:,} after the dead time cut of "
        f"{args.dead_time_tu} TU ({100 * n_dt_hits / max(n_selected, 1):.2f}%), {grouper.n_groups:,} hit groups, "
        f"took {time.perf_counter() - t_start:.1f}s")

if __name__ == "__main__":
    main()
