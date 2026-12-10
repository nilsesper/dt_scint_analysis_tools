#################################################################
### dumpfile (.txt) -> ROOT file of dumpfile hits (tree "dumpfile_hits")
# Every data word of the dumpfile becomes one row: the decoded fields (tdc, bx, oc, ro_ch, ch), the timestamp ts (TU)
# and idx, the number of the data word in the dumpfile (counted from 0, the skipped words included).
# The rows stay in the order of the dumpfile; nothing is selected or sorted.
# The dumpfile is read in blocks of --block_lines lines, so files larger than the memory work as well.
#################################################################

import argparse
import os
import time

import dtscint.format.timestamp as timestamp_format
import dtscint.dumpfile.load as dumpfile_load
import dtscint.format.dumpfile_hit as dumpfile_format
import dtscint.rootfile.save as save_root
from dtscint.terminal.output import log

# ---------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Convert a dumpfile (.txt) into a ROOT file of dumpfile hits.")
    parser.add_argument("--dumpfile", type=str, required=True, help="input file path: dumpfile (.txt)")
    parser.add_argument("--output_file", type=str, required=True, help="output file path: dumpfile hits (.root)")
    parser.add_argument("--n_lines_to_skip", type=int, default=0,
                        help="lines at the start of the dumpfile which are left out (e.g. old hits still in the readout buffer)")
    parser.add_argument("--block_lines", type=int, default=5_000_000, help="number of dumpfile lines read and written at once")
    args = parser.parse_args()

    label = "dumpfile -> root"
    if not os.path.isfile(args.dumpfile):
        raise FileNotFoundError(f"Dumpfile not found: {args.dumpfile}")
    log(f"[{label}] START \"{args.dumpfile}\" ({os.path.getsize(args.dumpfile) / 1e6:.1f} MB) -> \"{args.output_file}\"")
    log(f"[{label}] {args.n_lines_to_skip:,} lines skipped, blocks of {args.block_lines:,} lines")

    t_start = time.perf_counter()
    timestamps = timestamp_format.TimestampBuilder()
    n_hits = 0
    i_block = 0
    with save_root.RootWriter(args.output_file) as output:
        output.create_tree(dumpfile_format.TREE, dumpfile_format.SCHEMA)
        for words, first_idx, fraction_done in dumpfile_load.read_blocks(args.dumpfile, args.block_lines, args.n_lines_to_skip):
            hits = dumpfile_load.hits_of_block(words, first_idx, timestamps)
            output.append(dumpfile_format.TREE, hits)
            i_block += 1
            n_hits += len(words)
            hits_per_second = n_hits / max(time.perf_counter() - t_start, 1e-9)
            log(f"[{label}] block {i_block:,}: {len(words):,} hits (idx {first_idx:,} - {first_idx + len(words) - 1:,}) | "
                f"{100 * fraction_done:5.1f}% of the file | {hits_per_second:,.0f} hits/s")

    if n_hits == 0:
        raise RuntimeError(f"No data words found in {args.dumpfile} (after skipping {args.n_lines_to_skip:,} lines)")
    log(f"[{label}] DONE. {n_hits:,} hits written, {timestamps.n_overflows:,} orbit counter overflows, "
        f"took {time.perf_counter() - t_start:.1f}s")

if __name__ == "__main__":
    main()

