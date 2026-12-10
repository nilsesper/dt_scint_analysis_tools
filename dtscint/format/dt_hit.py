###########################################
### ROOT FILE FORMAT: DT CHAMBER RAW HITS
###########################################

import numpy as np
from dtscint.format.definition import DTYPES

### root file schema

# root tree name
TREE = "dt_hit"

# column dtypes for this tree
SCHEMA = {
    # timestamp
    "ts": DTYPES["ts"],
    # channel
    "sl": DTYPES["sl"],
    "ly": DTYPES["ly"],
    "wi": DTYPES["wi"],
    "conn_id": DTYPES["conn_id"], # index of the connector in the OBDT mapping
    "fe_id": DTYPES["fe_id"], # index in _fe_idx_list
    "ch_id": DTYPES["ch_id"], # wire of the current frontend connector, 0-15
    # referencing
    "idx": DTYPES["idx"],
    "dumpfile_hit_idx": DTYPES["idx"],
    "group_idx": DTYPES["idx"], # hit group: hits of the whole chamber without a gap > HIT_GROUP_GAP_TU (dt/hit_group.py)
}

### hit grouping

# a new hit group starts after a gap of more than this between two consecutive dt hits of the chamber (TU): 2 us
HIT_GROUP_GAP_TU = 2560


