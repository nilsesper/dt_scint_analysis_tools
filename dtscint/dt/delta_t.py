###########################################
### TIME DIFFERENCES OF CONSECUTIVE DT HITS OF THE SAME CELL
###########################################
# For every cell, the hits are sorted by time and the difference to the previous hit of the same cell is taken:
# delta_t = ts(hit) - ts(previous hit of this cell). The first hit of every cell has no previous hit and gives no row.
#
# The dt hits are processed chunk by chunk (files larger than the memory). The calculator remembers the last hit of
# every cell, so the first hit of a cell in the next chunk is paired with the last hit of the same cell in the earlier
# chunks:
#
#     calculator = delta_t.DeltaTCalculator()
#     for chunk in ...:                                   # dt hits with "ts", "sl", "ly", "wi", "fe_id", "idx"
#         rows = calculator.add(chunk)                    # {branch: array} with the branches of format/dt_delta_t.py
#
# Inside a chunk the hits are sorted by (cell, ts). Across chunks the dt hits are expected in time order for every
# single cell (true for the readout, where the hits of one channel come in time order); a hit which is earlier than
# the last hit of its cell in an earlier chunk gives a negative delta_t and is counted in n_negative.
# The rows come out sorted by cell, then time, inside every chunk.

import numpy as np

import dtscint.format.dt_delta_t as delta_t_format
import dtscint.geometry.dt_cells as dt_cells

class DeltaTCalculator:

    def __init__(self):
        # arrays indexed by the cell number (dt_cells.cell_number)
        self.has_last = np.zeros(dt_cells.N_CELL_NUMBERS, dtype=bool)        # cell had a hit in an earlier chunk
        self.last_ts = np.zeros(dt_cells.N_CELL_NUMBERS, dtype=np.int64)     # ts of the last hit of every cell so far
        self.last_idx = np.zeros(dt_cells.N_CELL_NUMBERS, dtype=np.uint64)   # dt hit idx of the last hit of every cell so far
        self.n_rows = 0                                      # rows given out so far (for the idx of the next rows)
        self.n_negative = 0                                  # negative time differences (hits out of time order)

    ### the time differences of the hits of one chunk, as {branch: array} with the branches of the delta_t schema
    def add(self, dt_hits):
        cell = dt_cells.cell_number(dt_hits["sl"], dt_hits["ly"], dt_hits["wi"])
        ts = dt_hits["ts"].astype(np.int64)
        idx = dt_hits["idx"].astype(np.uint64)
        if len(cell) == 0:
            return self.empty_rows()

        # sort by cell, then by time
        order = np.lexsort((ts, cell))
        cell, ts, idx = cell[order], ts[order], idx[order]
        sl, ly, wi = dt_hits["sl"][order], dt_hits["ly"][order], dt_hits["wi"][order]
        fe_id = dt_hits["fe_id"][order]

        # previous hit of every hit: the hit before in the sorted list if it is of the same cell,
        # for the first hit of a cell in this chunk the last hit of this cell in the earlier chunks
        is_first = np.ones(len(cell), dtype=bool)
        is_first[1:] = (cell[1:] != cell[:-1])
        prev_ts = np.empty_like(ts)
        prev_idx = np.empty_like(idx)
        prev_ts[1:], prev_idx[1:] = ts[:-1], idx[:-1]
        prev_ts[is_first] = self.last_ts[cell[is_first]]
        prev_idx[is_first] = self.last_idx[cell[is_first]]
        has_prev = ~is_first | self.has_last[cell]

        # remember the last hit of every cell of this chunk
        is_last = np.ones(len(cell), dtype=bool)
        is_last[:-1] = cell[:-1] != cell[1:]
        self.last_ts[cell[is_last]] = ts[is_last]
        self.last_idx[cell[is_last]] = idx[is_last]
        self.has_last[cell[is_last]] = True

        delta = ts[has_prev] - prev_ts[has_prev]
        self.n_negative += int(np.sum(delta < 0))
        n = len(delta)
        rows = {
            "delta_t": delta,
            "sl": sl[has_prev], "ly": ly[has_prev], "wi": wi[has_prev], "fe_id": fe_id[has_prev],
            "idx": np.arange(self.n_rows, self.n_rows + n, dtype=np.uint64),
            "dt_hit_idx": idx[has_prev],
            "prev_dt_hit_idx": prev_idx[has_prev],
        }
        self.n_rows += n
        ordered = {}
        for branch in delta_t_format.SCHEMA:
            ordered[branch] = rows[branch]
        return ordered

    def empty_rows(self):
        rows = {}
        for branch in delta_t_format.SCHEMA:
            rows[branch] = np.zeros(0, dtype=delta_t_format.SCHEMA[branch])
        return rows