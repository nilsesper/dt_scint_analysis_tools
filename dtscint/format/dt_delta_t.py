###########################################
### ROOT FILE FORMAT: TIME DIFFERENCES OF CONSECUTIVE DT HITS OF THE SAME CELL
###########################################

import numpy as np
from dtscint.format.definitions import DTYPES

### root file schema

# root tree name
TREE = "dt_delta_t"

# column dtypes for this tree: one row per pair of consecutive (in time) hits of the same cell
SCHEMA = {
    # time difference: ts of the later hit - ts of the earlier hit (TU)
    "delta_t": DTYPES["ts"],
    # cell
    "sl": DTYPES["sl"],
    "ly": DTYPES["ly"],
    "wi": DTYPES["wi"],
    "fe_id": DTYPES["fe_id"],
    # referencing
    "idx": DTYPES["idx"],              # up-counting number of the rows of this tree
    "dt_hit_idx": DTYPES["idx"],       # idx of the later dt hit
    "prev_dt_hit_idx": DTYPES["idx"],  # idx of the earlier dt hit
}

# names of the histograms in the same file (TH1D): full chamber, per superlayer, per layer, per frontend connector
HIST_CHAMBER = "delta_t_chamber"
def hist_sl(sl):
    return f"delta_t_sl{sl}"
def hist_layer(sl, ly):
    return f"delta_t_sl{sl}_ly{ly}"
def hist_fe(sl, fe_name):
    return f"delta_t_sl{sl}_fe{fe_name}"
