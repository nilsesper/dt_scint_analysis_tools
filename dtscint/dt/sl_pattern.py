###########################################
### DT SUPERLAYER PATTERNS: 4 hits of one superlayer from one muon
###########################################
# A pattern shape gives the 4 cells (one per layer) a muon can cross in a superlayer, by the wire of every layer
# relative to the wire of layer 3 ("rel_wis"). The wires of layers 0 and 2 are half a cell to the right of the wires
# of layers 1 and 3 (in all superlayers). Cells of the shapes = O, layer 3 on top:
#
# ly  [+a]                         [-a]
# 3   | - | - | O | - | - |        | - | - | O | - | - |
# 2     | - | - | O | - | - |        | - | O | - | - | - |
# 1   | - | - | O | - | - |        | - | - | O | - | - |
# 0     | - | - | O | - | - |        | - | O | - | - | - |
#
# ly  [+b]                         [-b]
# 3   | - | - | O | - | - |        | - | - | O | - | - |
# 2     | - | O | - | - | - |        | - | - | O | - | - |
# 1   | - | - | O | - | - |        | - | - | O | - | - |
# 0     | - | - | O | - | - |        | - | O | - | - | - |
#
# ly  [+c]                         [-c]
# 3   | - | - | O | - | - |        | - | - | O | - | - |
# 2     | - | - | O | - | - |        | - | O | - | - | - |
# 1   | - | - | - | O | - |        | - | O | - | - | - |
# 0     | - | - | O | - | - |        | - | O | - | - | - |
#
# (the wider shapes +d / -d are not used: they cannot distinguish the lateralities rrll and llrr)
#
# Pattern: every set of 4 hits, one in each cell of a shape, with max(ts) - min(ts) <= ts_window. All combinations are
# found, also when a cell has several hits within the window (e.g. a second hit shortly after the first one): each one
# gives its own pattern. The result does not depend on the order of the hits; competing patterns (sharing hits) are
# resolved later, by the fits.
#
# Search: every pattern has exactly one hit in layer 3, its "anchor". For every hit of layer 3 and every shape, the
# cells of the other layers are given by the shape. The hits of these cells within ts_window around the anchor are the
# candidates; all combinations of one candidate per layer are formed and the ones within ts_window are kept. As every
# pattern has one anchor, every pattern is found exactly once.
#   - The candidates are found for all anchors at once, cell by cell: the hits of a cell are sorted by time, so the
#     hits within the time window of an anchor are one block of them (found with np.searchsorted).
#   - Most anchors have exactly one candidate in every layer: their pattern is formed for all of them at once.
#     The few anchors with several candidates in a layer (e.g. a second hit shortly after the first one) get all
#     their combinations one by one, in a loop.
# A cell with more than MAX_CANDIDATES_PER_CELL candidates around an anchor (very noisy cell) gives no pattern with
# this anchor and shape; these cases are counted (n_skipped_anchors), so they show up in the log.
#
# The dt hits are processed chunk by chunk, in time order (dt hit file). An anchor is searched once all hits up to
# ts_window after it are known (later chunks only have later hits); the hits which can still be candidates of the
# anchors not searched yet wait for the next chunk. So the result does not depend on the chunk size:
#
#     finder = sl_pattern.PatternFinder(ts_window)
#     for chunk in ...:                         # dt hits with "ts", "sl", "ly", "wi", "idx", sorted by time
#         patterns = finder.add(chunk)          # {branch: array} with the branches of format/dt_sl_pattern.py
#     patterns = finder.flush()                 # the patterns of the last anchors, at the end
#
# The patterns come sorted by the idx of their anchor (hit of layer 3), then pat_type, then the idx of the hits of
# layer 0, 1, 2.

import itertools
import numpy as np

import dtscint.dt.drift as drift
import dtscint.format.dt_sl_pattern as sl_pattern_format
import dtscint.geometry.dt_cells as dt_cells

# -----------------------------------------
# pattern shapes
# -----------------------------------------

# pat_type = index in this list
#   "rel_wis":      wire of layer 0, 1, 2, 3 relative to the wire of layer 3
#   "lateralities": possible lateralities of the hits of layer 0, 1, 2, 3: -1 = track at smaller position than the
#                   wire (left in the sketches), +1 = larger position (right)
#   "alpha_range":  allowed track angle (rad) in the fit
SHAPES = [
    {"name": "+a", "rel_wis": [0, 0, 0, 0],
     "lateralities": [[-1, 1, -1, -1], [-1, 1, -1, 1], [1, 1, -1, -1], [1, 1, -1, 1]],      # lrll lrlr rrll rrlr
     "alpha_range": (-1.0164888305933455, 0.4939413689195812)},
    {"name": "-a", "rel_wis": [-1, 0, -1, 0],
     "lateralities": [[1, -1, 1, 1], [1, -1, 1, -1], [-1, -1, 1, 1], [-1, -1, 1, -1]],      # rlrr rlrl llrr llrl
     "alpha_range": (-0.4939413689195812, 1.0164888305933455)},
    {"name": "+b", "rel_wis": [0, 0, -1, 0],
     "lateralities": [[1, 1, 1, -1], [-1, 1, 1, -1], [-1, -1, 1, -1]],                      # rrrl lrrl llrl
     "alpha_range": (-1.0164888305933455, 0.0)},
    {"name": "-b", "rel_wis": [-1, 0, 0, 0],
     "lateralities": [[-1, -1, -1, 1], [1, -1, -1, 1], [1, 1, -1, 1]],                      # lllr rllr rrlr
     "alpha_range": (0.0, 1.0164888305933455)},
    {"name": "+c", "rel_wis": [0, 1, 0, 0],
     "lateralities": [[1, -1, -1, -1], [1, -1, -1, 1], [1, -1, 1, 1]],                      # rlll rllr rlrr
     "alpha_range": (-1.0164888305933455, 0.0)},
    {"name": "-c", "rel_wis": [-1, -1, -1, 0],
     "lateralities": [[-1, 1, 1, 1], [-1, 1, 1, -1], [-1, 1, -1, -1]],                      # lrrr lrrl lrll
     "alpha_range": (0.0, 1.0164888305933455)},
]
N_LAYERS = sl_pattern_format.N_LAYERS

### largest time difference between the hits of a pattern (TU)
# "fixed_vd": for fits with the nominal drift velocity, "free_vd": for fits with free drift velocity (wider)
TS_WINDOWS = {
    "fixed_vd": drift.MAX_DRIFT_TIME_TU + drift.T0_TOLERANCE_TU,
    "free_vd": drift.MAX_DRIFT_TIME_VD_MIN_TU + drift.T0_TOLERANCE_TU,
}

# -----------------------------------------
# pattern search
# -----------------------------------------

# layer of the anchor hit of every pattern (all shapes have a hit in it)
ANCHOR_LAYER = 3
# largest number of hits of one cell around an anchor which are combined (more: very noisy cell, the anchor is skipped)
MAX_CANDIDATES_PER_CELL = 16

# number of cells of a superlayer: cell number in a superlayer = ly * MAX_WIRES + wi
N_CELLS_IN_SL = N_LAYERS * dt_cells.MAX_WIRES

### the hits of every cell of a superlayer, in time order
# returns (hits_by_cell, cell_start, cell_count): hits_by_cell is the list of the positions of all hits, grouped by cell
# and in time order inside every cell; the hits of cell c are hits_by_cell[cell_start[c] : cell_start[c] + cell_count[c]]
def hits_of_cells(cell):
    hits_by_cell = np.argsort(cell, kind="stable")   # the hits are sorted by time, the stable sort keeps this order in a cell
    cell_count = np.bincount(cell, minlength=N_CELLS_IN_SL)
    cell_start = np.cumsum(cell_count) - cell_count
    return hits_by_cell, cell_start, cell_count

### candidates of every anchor in one layer: the hits of the cell anchor_cell within ts_window around the anchor
# anchor_cell: cell of the layer for every anchor (-1: the wire does not exist); returns (first, count): the candidates
# of anchor a are hits_by_cell[first[a] : first[a] + count[a]]
def find_candidates(anchor_ts, anchor_cell, ts, ts_window, hits_by_cell, cell_start, cell_count):
    first = np.zeros(len(anchor_ts), dtype=np.int64)
    count = np.zeros(len(anchor_ts), dtype=np.int64)
    for c in np.unique(anchor_cell[anchor_cell >= 0]):
        of_cell = (anchor_cell == c)                                       # the anchors which need cell c
        cell_hits = hits_by_cell[cell_start[c] : cell_start[c] + cell_count[c]]
        cell_ts = ts[cell_hits]                                          # sorted by time
        lower = np.searchsorted(cell_ts, anchor_ts[of_cell] - ts_window, side="left")    # first hit at >= ts - window
        upper = np.searchsorted(cell_ts, anchor_ts[of_cell] + ts_window, side="right")   # first hit at > ts + window
        first[of_cell] = cell_start[c] + lower
        count[of_cell] = upper - lower
    return first, count

### patterns in the hits of one superlayer, sorted by time
# ly, wi, ts: arrays of the hits; may_be_anchor: bool array, the hits of layer 3 whose patterns are searched
# returns (pat_type, positions, n_skipped): pat_type of every pattern, the positions (index in the given arrays) of its
# hits of layer 0-3, shape (n_patterns, 4), and the number of skipped (anchor, shape) because of a very noisy cell
def find_patterns_in_superlayer(ly, wi, ts, ts_window, may_be_anchor):
    ly = ly.astype(np.int64)
    wi = wi.astype(np.int64)
    ts = ts.astype(np.int64)
    hits_by_cell, cell_start, cell_count = hits_of_cells(ly * dt_cells.MAX_WIRES + wi)
    anchors = np.flatnonzero((ly == ANCHOR_LAYER) & may_be_anchor)
    other_layers = [pattern_ly for pattern_ly in range(N_LAYERS) if pattern_ly != ANCHOR_LAYER]

    found_pat_type = []
    found_positions = []
    n_skipped = 0
    for pat_type in range(len(SHAPES)):
        rel_wis = SHAPES[pat_type]["rel_wis"]

        # candidates of every anchor in the cells of the other layers of the shape
        first, count = {}, {}
        for pattern_ly in other_layers:
            pattern_wi = wi[anchors] - rel_wis[ANCHOR_LAYER] + rel_wis[pattern_ly]
            wire_exists = (pattern_wi >= 0) & (pattern_wi < dt_cells.MAX_WIRES)
            pattern_cell = np.where(wire_exists, pattern_ly * dt_cells.MAX_WIRES + pattern_wi, -1)
            first[pattern_ly], count[pattern_ly] = find_candidates(ts[anchors], pattern_cell, ts, ts_window,
                                                                   hits_by_cell, cell_start, cell_count)

        # anchors with candidates in all layers (not too many: very noisy cell)
        has_all = np.ones(len(anchors), dtype=bool)
        only_one = np.ones(len(anchors), dtype=bool)
        too_many = np.zeros(len(anchors), dtype=bool)
        for pattern_ly in other_layers:
            has_all &= (count[pattern_ly] >= 1)
            only_one &= (count[pattern_ly] == 1)
            too_many |= (count[pattern_ly] > MAX_CANDIDATES_PER_CELL)
        n_skipped += int(np.count_nonzero(has_all & too_many))
        has_all &= ~too_many

        # anchors with one candidate in every layer: one combination each, all at once
        one = np.flatnonzero(has_all & only_one)
        positions_one = np.zeros((len(one), N_LAYERS), dtype=np.int64)
        positions_one[:, ANCHOR_LAYER] = anchors[one]
        for pattern_ly in other_layers:
            positions_one[:, pattern_ly] = hits_by_cell[first[pattern_ly][one]]

        # anchors with several candidates in a layer: all combinations, one by one
        positions_more = []
        for a in np.flatnonzero(has_all & ~only_one):
            candidates = []
            for pattern_ly in other_layers:
                candidates.append(hits_by_cell[first[pattern_ly][a] : first[pattern_ly][a] + count[pattern_ly][a]])
            for combination in itertools.product(*candidates):
                pattern = np.zeros(N_LAYERS, dtype=np.int64)
                pattern[ANCHOR_LAYER] = anchors[a]
                for pattern_ly, hit in zip(other_layers, combination):
                    pattern[pattern_ly] = hit
                positions_more.append(pattern)
        positions = np.concatenate((positions_one, np.array(positions_more, dtype=np.int64).reshape(-1, N_LAYERS)))

        # the 4 hits close in time
        pattern_ts = ts[positions]
        in_window = (np.amax(pattern_ts, axis=1) - np.amin(pattern_ts, axis=1) <= ts_window)
        found_pat_type.append(np.full(np.count_nonzero(in_window), pat_type, dtype=np.int64))
        found_positions.append(positions[in_window])

    pat_type = np.concatenate(found_pat_type)
    positions = np.concatenate(found_positions)
    return pat_type, positions, n_skipped

### patterns of the dt hits of all superlayers (hits sorted by time, with "ts", "sl", "ly", "wi", "idx")
# may_be_anchor: bool array, the hits of layer 3 whose patterns are searched (None: all)
# returns ({branch: array} with the branches of the pattern schema except idx, number of skipped (anchor, shape));
# the patterns are sorted by the idx of their anchor (hit of layer 3), then pat_type, then the idx of the hits of layer 0, 1, 2
def find_patterns(dt_hits, ts_window, may_be_anchor=None):
    if may_be_anchor is None:
        may_be_anchor = np.ones(len(dt_hits["ts"]), dtype=bool)
    columns = {"sl": [], "pat_type": [], "wi": [], "ts": [], "dt_hit_idx": []}
    n_skipped = 0
    for sl in dt_cells.superlayers():
        in_sl = np.flatnonzero(dt_hits["sl"] == sl)
        pat_type, positions, n_skipped_sl = find_patterns_in_superlayer(dt_hits["ly"][in_sl], dt_hits["wi"][in_sl], dt_hits["ts"][in_sl],
                                                                        ts_window, may_be_anchor[in_sl])
        n_skipped += n_skipped_sl
        rows = in_sl[positions]  # rows of the hits in dt_hits, shape (n_patterns, 4)
        columns["sl"].append(np.full(len(pat_type), sl))
        columns["pat_type"].append(pat_type)
        columns["wi"].append(dt_hits["wi"][rows].reshape(-1, N_LAYERS))
        columns["ts"].append(dt_hits["ts"][rows].reshape(-1, N_LAYERS))
        columns["dt_hit_idx"].append(dt_hits["idx"][rows].reshape(-1, N_LAYERS))
    patterns = {}
    for branch in columns:
        dtype = sl_pattern_format.SCHEMA[branch]
        if isinstance(dtype, tuple):
            dtype = dtype[0]
        patterns[branch] = np.concatenate(columns[branch]).astype(dtype)
    hit_idx = patterns["dt_hit_idx"]
    order = np.lexsort((hit_idx[:, 2], hit_idx[:, 1], hit_idx[:, 0], patterns["pat_type"], hit_idx[:, ANCHOR_LAYER]))
    for branch in patterns:
        patterns[branch] = patterns[branch][order]
    return patterns, n_skipped

# -----------------------------------------
# chunk by chunk
# -----------------------------------------

class PatternFinder:

    def __init__(self, ts_window):
        self.ts_window = ts_window
        self.window = int(np.floor(ts_window))
        self.hits = None         # hits not needed any more are dropped; the rest waits for the next chunk
        self.searched_idx = -1   # idx of the last hit which was allowed as anchor (all hits up to it are done)
        self.n_patterns = 0      # patterns given out so far (for the idx of the next patterns)
        self.n_skipped = 0       # (anchor, shape) skipped because of a very noisy cell (MAX_CANDIDATES_PER_CELL)

    ### the patterns of the anchors which are complete: all hits up to ts_window after the anchor are known
    def add(self, dt_hits):
        n_new = len(dt_hits["ts"])
        if n_new > 0:
            if np.any(np.diff(dt_hits["ts"]) < 0) or np.any(np.diff(dt_hits["idx"].astype(np.int64)) <= 0):
                raise ValueError("The dt hits have to be sorted by time (dt hit file of root-to-dt_hit.py)")
            if self.hits is not None and len(self.hits["idx"]) > 0 and dt_hits["idx"][0] <= self.hits["idx"][-1]:
                raise ValueError("The chunks of dt hits have to come in the order of the file")
        # the waiting hits first
        if self.hits is None:
            self.hits = dict(dt_hits)  # own dict: the arrays are replaced below, the dict of the caller stays as it is
        else:
            hits = {}
            for branch in dt_hits:
                hits[branch] = np.concatenate((self.hits[branch], dt_hits[branch]))
            self.hits = hits
        if len(self.hits["ts"]) == 0:
            return self.output(None)
        # an anchor is complete if a later chunk cannot have a hit within ts_window after it (the next hits have ts >= last ts)
        last_ts = int(self.hits["ts"][-1])
        is_complete = self.hits["ts"].astype(np.int64) + self.window < last_ts
        patterns = self.search(is_complete)
        # keep the hits which can still be a candidate of an anchor which is not complete: ts >= last_ts - 2 * window
        keep = self.hits["ts"].astype(np.int64) >= last_ts - 2 * self.window
        for branch in self.hits:
            self.hits[branch] = self.hits[branch][keep]
        return self.output(patterns)

    ### the patterns of all anchors which are left, at the end of the input
    def flush(self):
        if self.hits is None or len(self.hits["ts"]) == 0:
            return self.output(None)
        patterns = self.search(np.ones(len(self.hits["ts"]), dtype=bool))
        self.hits = None
        return self.output(patterns)

    ### search the patterns of the anchors which are not done yet and are allowed now
    def search(self, allowed):
        # allowed and not searched before (the hits searched before are the first ones, up to searched_idx)
        may_be_anchor = allowed & (self.hits["idx"].astype(np.int64) > self.searched_idx)
        patterns, n_skipped = find_patterns(self.hits, self.ts_window, may_be_anchor)
        self.n_skipped += n_skipped
        if np.any(may_be_anchor):
            self.searched_idx = int(np.amax(self.hits["idx"][may_be_anchor]))
        return patterns

    ### patterns with their idx, branches in the order of the schema
    def output(self, patterns):
        if patterns is None:
            ordered = {}
            for branch in sl_pattern_format.SCHEMA:
                dtype = sl_pattern_format.SCHEMA[branch]
                if isinstance(dtype, tuple):
                    ordered[branch] = np.zeros((0,) + dtype[1], dtype=dtype[0])
                else:
                    ordered[branch] = np.zeros(0, dtype=dtype)
            return ordered
        n = len(patterns["sl"])
        patterns["idx"] = np.arange(self.n_patterns, self.n_patterns + n, dtype=sl_pattern_format.SCHEMA["idx"])
        self.n_patterns += n
        ordered = {}
        for branch in sl_pattern_format.SCHEMA:
            ordered[branch] = patterns[branch]
        return ordered


