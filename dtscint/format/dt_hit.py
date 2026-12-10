###########################################
### ROOT FILE FORMAT: DT CHAMBER RAW HITS
###########################################

import numpy as np
from dtscint.format.definitions import DTYPES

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
}

