###########################################
### DT HITS
###########################################
# A dumpfile hit belongs to the dt chamber if its readout channel (ro_ch) is an OBDT board of the readout mapping
# (readout/dt_mapping.py) and its channel (ch) is connected to a cell (sl, ly, wi) of the chamber geometry
# (geometry/dt_chamber.py). All other dumpfile hits (other boards, e.g. the scintillator, and OBDT channels without a
# cell) are left out.
#
#     dt_hits = dt_hit.dt_hits_from_dumpfile_hits(dumpfile_hits, channels)    # without idx
#     dt_hits = dt_hit.with_idx(dt_hits, first_idx)                           # after sorting by time
#
# Every dt hit keeps the idx of its dumpfile hit ("dumpfile_hit_idx"). Its own idx is given after the dt hits are
# sorted by time: idx = row number in the dt hit file (counted from 0, without gaps), so the idx order is the time order.

import numpy as np

from dtscint.format import dt_hit as dt_hit_format
from dtscint.geometry.hardware import DT_CHAMBER
from dtscint.readout.mapping import DT_READOUT_MAPPING, FE_IDX_LIST, FE_CHANNELS_LAYERS
from dtscint.format.dumpfile_hit import N_CH, N_RO_CH

# the cell keys a channel gets from the mapping, in the order of the dt hit schema
CELL_KEYS = ["sl", "ly", "wi", "conn_id", "fe_id", "ch_id"]

# -----------------------------------------
# channel -> cell
# -----------------------------------------

### the cell of one channel of a frontend connector, or None if this wire has no wire in the chamber
# wire ch_id (0-15) of frontend connector fe_id -> wire 4 * fe_id + ch_id // 4, layer FE_CHANNELS_LAYERS[ch_id % 4]
def cell_of_wire(sl, fe_id, ch_id):
    ly = FE_CHANNELS_LAYERS[ch_id % 4]
    wi = 4 * fe_id + ch_id // 4
    layer = DT_CHAMBER["sls"][sl]["lys"][ly]
    if wi < layer["min_wi"] or wi > layer["max_wi"]:
        return None
    return sl, ly, wi

### lookup table of all OBDT channels with a cell: {(ro_ch, ch): {"sl", "ly", "wi", "conn_id", "fe_id", "ch_id"}}
# conn_id: index of the connector in the OBDT mapping of its board, fe_id: index of the frontend connector in FE_IDX_LIST
# Stops with an error if one channel would be connected to two different cells (error in the mapping).
def channel_table(mapping=DT_READOUT_MAPPING):
    table = {}
    for ro_ch in mapping:
        for conn_id, connector in enumerate(mapping[ro_ch].values()):
            if connector["fe"] is None:
                continue  # connector not connected to the chamber
            fe_id = FE_IDX_LIST.index(connector["fe"])
            for ch_id, ch in enumerate(connector["chs"]):
                cell = cell_of_wire(connector["sl"], fe_id, ch_id)
                if cell is None:
                    continue  # wire without wire (e.g. beyond the last wire of the layer)
                sl, ly, wi = cell
                entry = {"sl": sl, "ly": ly, "wi": wi, "conn_id": conn_id, "fe_id": fe_id, "ch_id": ch_id}
                if (ro_ch, ch) in table and table[(ro_ch, ch)] != entry:
                    raise ValueError(f"Readout mapping: channel ro_ch={ro_ch}, ch={ch} is connected to two cells: "
                                     f"{table[(ro_ch, ch)]} and {entry}")
                table[(ro_ch, ch)] = entry
    return table

### the lookup table as arrays indexed [ro_ch, ch], for all hits at once:
# (is_dt_channel: bool array, {key: array of the cell key})
def channel_arrays(table):
    is_dt_channel = np.zeros((N_RO_CH, N_CH), dtype=bool)
    values = {}
    for key in CELL_KEYS:
        values[key] = np.zeros((N_RO_CH, N_CH), dtype=dt_hit_format.SCHEMA[key])
    for (ro_ch, ch), entry in table.items():
        is_dt_channel[ro_ch, ch] = True
        for key in CELL_KEYS:
            values[key][ro_ch, ch] = entry[key]
    return is_dt_channel, values

# -----------------------------------------
# dumpfile hits -> dt hits
# -----------------------------------------

### the dt hits among dumpfile hits, as {branch: numpy array} with the branches of the dt hit schema
# dumpfile_hits: {branch: array} with at least "ro_ch", "ch", "ts", "idx" (e.g. one chunk of the dumpfile hit file)
# channels:      channel_table() (made once, not for every chunk)
# excluded_cells: optional set of cells (sl, ly, wi) whose hits are left out (e.g. masked or dead wires)
def dt_hits_from_dumpfile_hits(dumpfile_hits, channels, excluded_cells=()):
    is_dt_channel, values = channel_arrays(channels)
    ro_ch = dumpfile_hits["ro_ch"].astype(np.int64)
    ch = dumpfile_hits["ch"].astype(np.int64)
    keep = is_dt_channel[ro_ch, ch]

    dt_hits = {}
    dt_hits["ts"] = dumpfile_hits["ts"][keep]
    for key in CELL_KEYS:
        dt_hits[key] = values[key][ro_ch[keep], ch[keep]]
    dt_hits["dumpfile_hit_idx"] = dumpfile_hits["idx"][keep]

    # hits of excluded cells
    if len(excluded_cells) > 0:
        is_excluded = np.zeros(len(dt_hits["ts"]), dtype=bool)
        for sl, ly, wi in excluded_cells:
            is_excluded |= (dt_hits["sl"] == sl) & (dt_hits["ly"] == ly) & (dt_hits["wi"] == wi)
        for key in dt_hits:
            dt_hits[key] = dt_hits[key][~is_excluded]

    return dt_hits

### the dt hits with their idx (first_idx, first_idx + 1, ...), branches in the order of the dt hit schema
# first_idx: number of dt hits written before (the idx is the row number in the dt hit file)
def with_idx(dt_hits, first_idx):
    n_dt_hits = len(dt_hits["ts"])
    ordered = {}
    for branch in dt_hit_format.SCHEMA:
        if branch == "idx":
            ordered[branch] = np.arange(first_idx, first_idx + n_dt_hits, dtype=dt_hit_format.SCHEMA["idx"])
        else:
            ordered[branch] = dt_hits[branch]
    return ordered

