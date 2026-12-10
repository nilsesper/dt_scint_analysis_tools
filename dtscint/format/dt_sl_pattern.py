###########################################
### ROOT FILE FORMAT: DT SUPERLAYER PATTERNS
###########################################
# One row per pattern: 4 dt hits, one in each layer of one superlayer, in the cells of a pattern shape
# (dt/sl_pattern.py SHAPES) and close in time. Layer ly of the pattern is entry ly of the arrays.

import numpy as np
from dtscint.format.definition import DTYPES

# root tree name
TREE = "dt_sl_pattern"

# number of layers of a superlayer = length of the arrays
N_LAYERS = 4

# column dtypes for this tree
SCHEMA = {
    # meantimer (dt/meantimer.py): the formula (laterality) of the shape with the smallest |D - expected|
    "mt_formula": np.uint8,                        # index of the formula in meantimer.MEANTIMER_FORMULAS[shape name]
    "mt_residual": np.float64,                     # (D - expected) / formula_scale of this formula (ns)
    # channel
    "sl": DTYPES["sl"],
    "pat_type": np.uint8,                          # index of the shape in dt/sl_pattern.py SHAPES
    "wi": (DTYPES["wi"], (N_LAYERS,)),             # wire of layer 0-3
    "ts": (DTYPES["ts"], (N_LAYERS,)),             # timestamp of the hit of layer 0-3 (TU)
    # referencing
    "idx": DTYPES["idx"],                          # row number of the pattern
    "dt_hit_idx": (DTYPES["idx"], (N_LAYERS,)),    # idx (= row number) of the dt hit of layer 0-3 in the dt hit file
    "group_idx": DTYPES["idx"],                    # hit group of the 4 dt hits (all in the same group)
}

