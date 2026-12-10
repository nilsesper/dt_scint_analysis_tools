
#
###########################################
### GENERAL DATA TYPE DEFINITIONS
###########################################

import numpy as np

### generic data types for keys / key tyoes

DTYPES = {
    # generic channel
    "ch": np.uint8,
    "ro_ch": np.uint8,

    # dt channel
    "sl": np.uint8,
    "ly": np.uint8,
    "wi": np.uint8,
    "conn_id": np.uint8,
    "fe_id": np.uint8,
    "ch_id": np.uint8,

    # raw htg timestamp
    "tdc": np.uint8,
    "bx": np.uint16,
    "oc": np.uint32,

    # converted timestamp
    "ts": np.int64,

    # references
    "idx": np.uint64,
}

