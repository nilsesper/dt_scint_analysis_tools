###########################################
### HIT GROUPS: dt hits of the whole chamber close in time
###########################################
# The dt hits (sorted by time) are divided into groups: a new group starts when the gap to the hit before (any cell of
# the chamber) is larger than gap_tu (format/dt_hit.py HIT_GROUP_GAP_TU). A muon crossing the chamber, a shower or a
# noise burst are one group each. As the hits are sorted by time, the hits of a group are consecutive rows of the
# dt hit file.
# The groups get an up-counting group_idx from 0. The hits are processed chunk by chunk; only the ts of the last hit
# and the last group_idx are kept from chunk to chunk, so the result does not depend on the chunk size:
#
#     grouper = hit_group.HitGrouper(gap_tu)
#     for chunk in ...:                           # dt hits with "ts", sorted by time, in the order of the file
#         chunk["group_idx"] = grouper.add(chunk["ts"])

import numpy as np

import dtscint.format.dt_hit as dt_hit_format

class HitGrouper:

    def __init__(self, gap_tu):
        self.gap_tu = gap_tu
        self.last_ts = None     # ts of the last hit of the earlier chunks
        self.last_group = -1    # group_idx of the last hit of the earlier chunks
        self.n_groups = 0       # number of groups so far

    ### group_idx of the hits of the next chunk (ts sorted)
    def add(self, ts):
        ts = np.asarray(ts, dtype=np.int64)
        if len(ts) == 0:
            return np.zeros(0, dtype=dt_hit_format.SCHEMA["group_idx"])
        if np.any(np.diff(ts) < 0) or (self.last_ts is not None and ts[0] < self.last_ts):
            raise ValueError("The dt hits have to be sorted by time to be grouped")
        # a hit starts a new group if the gap to the hit before is larger than gap_tu
        starts_group = np.zeros(len(ts), dtype=bool)
        starts_group[1:] = np.diff(ts) > self.gap_tu
        if self.last_ts is None:
            starts_group[0] = True
        else:
            starts_group[0] = ts[0] - self.last_ts > self.gap_tu
        group_idx = self.last_group + np.cumsum(starts_group)
        self.last_ts = ts[-1]
        self.last_group = int(group_idx[-1])
        self.n_groups = self.last_group + 1
        return group_idx.astype(dt_hit_format.SCHEMA["group_idx"])

