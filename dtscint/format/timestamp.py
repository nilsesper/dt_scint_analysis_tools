###########################################
### TIMESTAMP DEFINITION AND CONVERSION
###########################################

import numpy as np

from dtscint.format.dumpfile_hit import ORBIT_COUNTER_RANGE, OC_JUMP_FOR_OVERFLOW, SCHEMA, BX_PER_ORBIT, TDC_PER_BX

# conversion to nanoseconds
TU_NS = 25 / 32  # ns per timestamp unit (1 TDC count)
TU_S = TU_NS * 1e-9 # s per timestamp unit

# ---------------------------------------------------------------
# timestamp building of hits
# ---------------------------------------------------------------

### timestamps of the data words, block by block, counting the orbit counter overflows from the start of the file
class TimestampBuilder:

    def __init__(self, orbit_counter_range=ORBIT_COUNTER_RANGE, oc_jump_for_overflow=OC_JUMP_FOR_OVERFLOW, ts_dtype=SCHEMA["ts"]):
        self.orbit_counter_range = orbit_counter_range
        self.oc_jump_for_overflow = oc_jump_for_overflow
        self.n_overflows = 0  # overflows found so far
        self.last_oc = None   # orbit counter of the last data word of the previous block
        self.ts_dtype = ts_dtype # dtype of generated ts

    ### timestamps (int64, TU) of the decoded data words of the next block
    # An overflow is a jump back of the orbit counter by more than oc_jump_for_overflow from one data word to the next;
    # every word after the jump gets one more overflow.
    def add(self, fields):
        oc = fields["oc"].astype(np.int64)
        if len(oc) == 0:
            return np.zeros(0, dtype=self.ts_dtype)
        if np.amax(oc) >= self.orbit_counter_range:
            raise ValueError(f"Orbit counter {np.amax(oc):,} found, but the orbit counter range is {self.orbit_counter_range:,}: "
                             f"set orbit_counter_range to the range of the setup")
        if self.last_oc is None:
            self.last_oc = oc[0]
        previous_oc = np.concatenate(([self.last_oc], oc[:-1]))  # orbit counter of the word before each word
        is_overflow = (previous_oc - oc) > self.oc_jump_for_overflow
        n_overflows = self.n_overflows + np.cumsum(is_overflow)    # overflows before (and at) each word
        self.n_overflows = int(n_overflows[-1])
        self.last_oc = oc[-1]
        orbit = oc + self.orbit_counter_range * n_overflows
        bx = fields["bx"].astype(np.int64)
        tdc = fields["tdc"].astype(np.int64)
        ts = tdc + TDC_PER_BX * (bx + BX_PER_ORBIT * orbit)
        ts = ts.astype(self.ts_dtype)
        return ts

# ---------------------------------------------------------------
# time sorting of hits that come almost in time order
# ---------------------------------------------------------------

# The hits of the different links (ro_ch) are not merged in time order: in the dumpfile, a hit can come after hits which
# are up to a few orbits later. A hit is only written when the latest hit seen so far is more
# than SORT_HORIZON_TU later, so no hit which comes later in the file can be earlier.
SORT_HORIZON_ORBITS = 1000
SORT_HORIZON_TU = SORT_HORIZON_ORBITS * BX_PER_ORBIT * TDC_PER_BX

### sorts a table that comes chunk by chunk ({branch: numpy array}, with branch "ts") by ts, without reading it all
#     sorter = TimestampSorter()
#     for chunk in chunks:
#         rows = sorter.add(chunk)    # rows which are final, sorted by ts
#     rows = sorter.flush()           # the rest, at the end
# The result is the same as sorting the whole table at once with a stable sort (hits with the same ts keep the order of the
# input), whatever the chunk size. A hit which is earlier than a hit already given out stops with an error (horizon too small).
class TimestampSorter:

    def __init__(self, horizon=SORT_HORIZON_TU):
        self.horizon = horizon
        self.waiting = None      # rows not given out yet, sorted by ts
        self.last_ts_out = None  # ts of the last row given out
        self.n_out = 0           # number of rows given out

    ### the rows of all chunks so far which are final, sorted by ts
    def add(self, rows):
        if len(rows["ts"]) > 0 and self.last_ts_out is not None and np.amin(rows["ts"]) < self.last_ts_out:
            raise ValueError(f"Hit with ts {np.amin(rows['ts']):,} comes after a hit with ts {self.last_ts_out:,} was written "
                             f"({(self.last_ts_out - np.amin(rows['ts'])) / (BX_PER_ORBIT * TDC_PER_BX):.1f} orbits later): "
                             f"increase SORT_HORIZON_ORBITS ({SORT_HORIZON_ORBITS})")
        # the waiting rows first: with the stable sort, rows with the same ts stay in the order of the input
        if self.waiting is None:
            merged = rows
        else:
            merged = {}
            for branch in rows:
                merged[branch] = np.concatenate((self.waiting[branch], rows[branch]))
        order = np.argsort(merged["ts"], kind="stable")
        merged_sorted = {}
        for branch in merged:
            merged_sorted[branch] = merged[branch][order]
        if len(merged_sorted["ts"]) == 0:
            self.waiting = merged_sorted
            return merged_sorted
        # final: more than the horizon earlier than the latest hit
        limit = merged_sorted["ts"][-1] - self.horizon
        n_final = int(np.searchsorted(merged_sorted["ts"], limit, side="left"))
        final, self.waiting = {}, {}
        for branch in merged_sorted:
            final[branch] = merged_sorted[branch][:n_final]
            self.waiting[branch] = merged_sorted[branch][n_final:]
        self.register_out(final)
        return final

    ### the remaining rows, at the end of the input
    def flush(self):
        if self.waiting is None:
            return None
        rest = self.waiting
        self.waiting = None
        self.register_out(rest)
        return rest

    def register_out(self, rows):
        if len(rows["ts"]) > 0:
            self.last_ts_out = rows["ts"][-1]
            self.n_out += len(rows["ts"])

