###########################################
### DEAD TIME OF THE DT CELLS
###########################################
# After a hit, a cell is dead for dead_time_tu: a hit less than dead_time_tu after the previous hit of the same cell is
# removed (e.g. afterpulses, see the delta_t distributions). The dead time starts again with every hit, also with a
# removed one ("extending" dead time, as in the old code). The first hit of a cell has no previous hit and is kept.
#
# The dt hits are processed chunk by chunk, in time order (dt hit file). The cut remembers the last hit of every cell,
# so the result does not depend on the chunk size:
#
#     cut = dead_time.DeadTimeCut(dead_time_tu)
#     for chunk in ...:                                   # dt hits with at least "ts", "sl", "ly", "wi"
#         kept = cut.add(chunk)                           # the hits of the chunk which are kept, in the same order

import numpy as np

import dtscint.geometry.dt_cells as dt_cells

DT_HIT_DEAD_TIME = 64 # TU, i.e. approx. 50 ns

class DeadTimeCut:

    def __init__(self, dead_time_tu):
        self.dead_time_tu = dead_time_tu
        # arrays indexed by the cell number (dt_cells.cell_number)
        self.has_last = np.zeros(dt_cells.N_CELL_NUMBERS, dtype=bool)      # cell had a hit in an earlier chunk
        self.last_ts = np.zeros(dt_cells.N_CELL_NUMBERS, dtype=np.int64)   # ts of the last hit of every cell so far
        self.n_in = 0       # hits given to the cut
        self.n_kept = 0     # hits kept

    ### the hits of one chunk which are kept (all branches, same order)
    def add(self, dt_hits):
        n = len(dt_hits["ts"])
        self.n_in += n
        if n == 0 or self.dead_time_tu <= 0:
            self.n_kept += n
            return dt_hits
        cell = dt_cells.cell_number(dt_hits["sl"], dt_hits["ly"], dt_hits["wi"])
        ts = dt_hits["ts"].astype(np.int64)

        # hits sorted by cell, in time order inside every cell (the chunk is sorted by time, the sort is stable)
        order = np.argsort(cell, kind="stable")
        cell_sorted, ts_sorted = cell[order], ts[order]

        # previous hit of the same cell: the hit before in the sorted list, or for the first hit of a cell in this
        # chunk the last hit of this cell in the earlier chunks
        is_first = np.ones(n, dtype=bool)
        is_first[1:] = (cell_sorted[1:] != cell_sorted[:-1])
        prev_ts = np.empty_like(ts_sorted)
        prev_ts[1:] = ts_sorted[:-1]
        prev_ts[is_first] = self.last_ts[cell_sorted[is_first]]
        has_prev = ~is_first | self.has_last[cell_sorted]
        keep_sorted = ~has_prev | (ts_sorted - prev_ts >= self.dead_time_tu)

        # remember the last hit of every cell (also a removed one: the dead time starts again with every hit)
        is_last = np.ones(n, dtype=bool)
        is_last[:-1] = (cell_sorted[:-1] != cell_sorted[1:])
        self.last_ts[cell_sorted[is_last]] = ts_sorted[is_last]
        self.has_last[cell_sorted[is_last]] = True

        # back to the order of the input
        keep = np.zeros(n, dtype=bool)
        keep[order] = keep_sorted
        kept = {}
        for branch in dt_hits:
            kept[branch] = dt_hits[branch][keep]
        self.n_kept += int(np.count_nonzero(keep))
        return kept
    