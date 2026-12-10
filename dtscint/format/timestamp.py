###########################################
### TIMESTAMP DEFINITION AND CONVERSION
###########################################

import numpy as np

from dtscint.format.dumpfile_hit import ORBIT_COUNTER_RANGE, OC_JUMP_FOR_OVERFLOW, SCHEMA, BX_PER_ORBIT, TDC_PER_BX

# conversion to nanoseconds
TU_NS = 25 / 32  # ns per timestamp unit (1 TDC count)
TU_S = TU_NS * 1e-9 # s per timestamp unit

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


