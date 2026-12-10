###########################################
### DT SUPERLAYER FITS: selection of the fits which share hits
###########################################
# Several patterns can use the same dt hit, e.g. a muon plus a secondary hit or a noise hit in one of its cells gives
# patterns which differ in one hit. Of fits which share at least one hit (same dt_hit_idx), only the one with the lowest
# chi2 / ndf is kept:
#     the fits of a hit group are sorted by chi2_ndf (equal chi2_ndf: by idx); going through them in this order, a fit is
#     kept if none of its hits is used by a fit kept before, otherwise it is removed.
# So the best fit removes all fits sharing a hit with it; a fit which only shares a hit with a removed fit stays.
# Fits without any shared hit are kept as they are. Hits of different hit groups (group_idx) are never the same, so
# the selection runs within a hit group.
#
# Afterwards, a hit group can still have more than one fit in a superlayer (fits without common hits, e.g. two muons
# close in time, a shower, or a muon plus a noise pattern); these groups are counted and the first ones are printed.
#
# The fits come chunk by chunk, sorted by group_idx (the order of the pattern search); the fits of the last hit group of
# a chunk wait for the next chunk, so that every hit group is complete when it is selected:
#
#     selection = sl_fit_selection.SharedHitSelection()
#     for chunk in ...:
#         kept_fits = selection.add(fits)      # {branch: array}, the kept fits of the complete hit groups
#     kept_fits = selection.flush()            # the kept fits of the last hit group

import numpy as np

from dtscint.terminal.output import log

# number of hit groups with several fits in a superlayer (after the selection) which are printed
N_PRINTED_MULTI_FIT_GROUPS = 10

# -----------------------------------------

### the fits of complete hit groups: kept[i] = False if fit i shares a hit with a fit of lower chi2 that is kept
# fits: {branch: array} with "dt_hit_idx", "chi2_ndf", "idx", "group_idx"; returns (kept, n_groups_with_shared_hits)
def keep_lowest_chi2_of_shared_hits(fits):
    n = len(fits["idx"])
    kept = np.ones(n, dtype=bool)
    if n == 0:
        return kept, 0
    # fits with a hit that is used by another fit as well
    hits = fits["dt_hit_idx"].reshape(-1)
    values, counts = np.unique(hits, return_counts=True)
    shared_hits = values[counts > 1]
    with_shared_hit = np.any(np.isin(fits["dt_hit_idx"], shared_hits), axis=1)
    rows_shared = np.flatnonzero(with_shared_hit)
    if len(rows_shared) == 0:
        return kept, 0

    # only these fits are selected: sorted by hit group, then chi2_ndf, then idx, so every hit group is one block
    order = np.lexsort((fits["idx"][rows_shared], fits["chi2_ndf"][rows_shared], fits["group_idx"][rows_shared]))
    rows_sorted = rows_shared[order]
    group_sorted = fits["group_idx"][rows_sorted]
    starts = np.flatnonzero(np.concatenate(([True], group_sorted[1:] != group_sorted[:-1])))
    ends = np.concatenate((starts[1:], [len(rows_sorted)]))
    hits_sorted = fits["dt_hit_idx"][rows_sorted].tolist()   # python lists: much faster in the loop than numpy rows
    for start, end in zip(starts, ends):
        used_hits = set()
        for k in range(start, end):
            if used_hits.isdisjoint(hits_sorted[k]):
                used_hits.update(hits_sorted[k])
            else:
                kept[rows_sorted[k]] = False
    return kept, len(starts)

### (group_idx, sl, number of fits) of the hit groups with more than one fit in a superlayer
def multi_fit_groups(fits):
    if len(fits["idx"]) == 0:
        return []
    # one number per (group_idx, sl): group_idx * 256 + sl (sl < 256)
    keys = fits["group_idx"].astype(np.int64) * 256 + fits["sl"].astype(np.int64)
    values, counts = np.unique(keys, return_counts=True)
    result = []
    for key, count in zip(values[counts > 1], counts[counts > 1]):
        result.append((int(key // 256), int(key % 256), int(count)))
    return result

class SharedHitSelection:

    def __init__(self):
        self.open_fits = None              # fits of the last hit group of the chunks so far (not selected yet)
        self.n_in = 0                      # fits given to add
        self.n_kept = 0                    # fits returned
        self.n_groups_with_shared_hits = 0 # hit groups in which fits share hits
        self.n_multi_fit_groups = 0        # (hit group, superlayer) with more than one fit after the selection

    ### the fits of one chunk (sorted by group_idx); returns the kept fits of the hit groups which are complete
    def add(self, fits):
        self.n_in += len(fits["idx"])
        if self.open_fits is not None:
            for branch in fits:
                fits[branch] = np.concatenate((self.open_fits[branch], fits[branch]))
        if len(fits["idx"]) == 0:
            self.open_fits = None
            return fits
        group_idx = fits["group_idx"].astype(np.int64)
        if np.any(np.diff(group_idx) < 0):
            raise ValueError("The fits are not sorted by group_idx (the order of dt_hit-to-dt_sl_pattern.py is needed)")
        # the last hit group may continue in the next chunk
        complete = group_idx != group_idx[-1]
        self.open_fits = {}
        complete_fits = {}
        for branch in fits:
            self.open_fits[branch] = fits[branch][~complete]
            complete_fits[branch] = fits[branch][complete]
        return self.select(complete_fits)

    ### the kept fits of the last hit group, at the end of the input
    def flush(self):
        if self.open_fits is None:
            return None
        fits = self.open_fits
        self.open_fits = None
        return self.select(fits)

    ### selection of complete hit groups
    def select(self, fits):
        kept, n_groups = keep_lowest_chi2_of_shared_hits(fits)
        self.n_groups_with_shared_hits += n_groups
        kept_fits = {}
        for branch in fits:
            kept_fits[branch] = fits[branch][kept]
        self.n_kept += len(kept_fits["idx"])
        for group, sl, count in multi_fit_groups(kept_fits):
            if self.n_multi_fit_groups < N_PRINTED_MULTI_FIT_GROUPS:
                of_group = (kept_fits["group_idx"] == group) & (kept_fits["sl"] == sl)
                log(f"WARNING: hit group {group:,}, SL {sl}: {count} fits without shared hits (idx {kept_fits['idx'][of_group].tolist()})")
            elif self.n_multi_fit_groups == N_PRINTED_MULTI_FIT_GROUPS:
                log(f"WARNING: more hit groups with several fits in a superlayer, not printed (number at the end)")
            self.n_multi_fit_groups += 1
        return kept_fits
