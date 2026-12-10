###########################################
### DT CELL OCCUPANCY: number of hits and hit rate of every cell
###########################################
# The dt hits are counted chunk by chunk, so files larger than the memory work as well:
#
#     counter = occupancy.CellCounter()
#     for chunk in ...:                        # dt hits with at least "sl", "ly", "wi", "ts"
#         counter.add(chunk)
#     counts = counter.counts                  # array [sl, ly, wi] (index 0 of sl is not used)
#     rates = counter.rates()                  # hits per second, same shape
#
# unusual_cells() finds the cells without hits and the cells far below / above the median rate of their superlayer.

import numpy as np

import dtscint.format.timestamp as timestamp_format
import dtscint.geometry.dt_cells as dt_cells

THRESHOLD_LOW_OCCUPANCY = 0.2
THRESHOLD_HIGH_OCCUPANCY = 5.0

# -----------------------------------------
# counting
# -----------------------------------------

### hits per cell, counted chunk by chunk, and the time range of the hits
class CellCounter:

    def __init__(self):
        self.counts = np.zeros(dt_cells.CELL_ARRAY_SHAPE, dtype=np.int64)  # [sl, ly, wi]
        self.ts_first = None  # smallest timestamp (TU) so far
        self.ts_last = None   # largest timestamp (TU) so far

    ### count the hits of one chunk: one cell number per hit, counted with bincount (no loop over the hits)
    def add(self, dt_hits):
        if len(dt_hits["sl"]) == 0:
            return
        cells = dt_cells.cell_number(dt_hits["sl"], dt_hits["ly"], dt_hits["wi"])
        self.counts += np.bincount(cells, minlength=dt_cells.N_CELL_NUMBERS).reshape(dt_cells.CELL_ARRAY_SHAPE)
        ts_min, ts_max = np.amin(dt_hits["ts"]), np.amax(dt_hits["ts"])
        self.ts_first = ts_min if self.ts_first is None else min(self.ts_first, ts_min)
        self.ts_last = ts_max if self.ts_last is None else max(self.ts_last, ts_max)

    ### time from the first to the last hit in seconds
    def duration_s(self):
        if self.ts_first is None:
            return 0.0
        return (float(self.ts_last) - float(self.ts_first)) * timestamp_format.TU_S

    ### hits per second of every cell (array [sl, ly, wi]); zeros if the duration is 0
    def rates(self):
        duration = self.duration_s()
        if duration <= 0:
            return np.zeros(self.counts.shape)
        return self.counts / duration

# -----------------------------------------
# unusual cells
# -----------------------------------------

### cells without hits, and cells below low_fraction x / above high_factor x the median rate of their superlayer
# values:          array [sl, ly, wi] (counts or rates)
# connected_cells: set of (sl, ly, wi) which have a readout channel; only these are checked
# returns {"no_hits": [...], "low": [...], "high": [...]}, each a list of (sl, ly, wi)
def unusual_cells(values, connected_cells, low_fraction=THRESHOLD_LOW_OCCUPANCY, high_factor=THRESHOLD_HIGH_OCCUPANCY):
    result = {"no_hits": [], "low": [], "high": []}
    for sl in dt_cells.superlayers():
        cells = [cell for cell in dt_cells.all_cells() if cell[0] == sl and cell in connected_cells]
        if len(cells) == 0:
            continue
        cell_values = np.array([values[cell] for cell in cells])
        median = np.median(cell_values[cell_values > 0]) if np.any(cell_values > 0) else 0
        for cell, value in zip(cells, cell_values):
            if value == 0:
                result["no_hits"].append(cell)
            elif value < low_fraction * median:
                result["low"].append(cell)
            elif value > high_factor * median:
                result["high"].append(cell)
    return result

### cells as text "sl:ly:wi,sl:ly:wi,..." (to copy into a mask list)
def cells_text(cells):
    return ",".join(f"{sl}:{ly}:{wi}" for sl, ly, wi in cells)