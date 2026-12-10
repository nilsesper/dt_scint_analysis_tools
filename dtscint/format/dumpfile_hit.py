###########################################
### ROOT FILE FORMAT: IMPORTED DUMPFILE HITS
###########################################

import numpy as np
from dtscint.format.definitions import DTYPES

### dumpfile hit format, coming directly from HTG box

# fields of a 64 bit data word: {name: (lowest bit, number of bits)}
# bits 25 - 31 are not used
FIELDS = {
    "ch":    (0, 8),    # bits 0 - 7:   channel of the readout board
    "bx":    (8, 12),   # bits 8 - 19:  bunch crossing
    "tdc":   (20, 5),   # bits 20 - 24: TDC count inside the bunch crossing
    "oc":    (32, 26),  # bits 32 - 57: orbit counter
    "ro_ch": (58, 6),   # bits 58 - 63: readout channel of the HTG box (= which board)
}

# time counters: ts = tdc + TDC_PER_BX * (bx + BX_PER_ORBIT * (oc + ORBIT_COUNTER_RANGE * number of overflows))
TDC_PER_BX = 32
BX_PER_ORBIT = 3564
ORBIT_COUNTER_RANGE = 2**16 #2**26
# the orbit counter has overflowed when it jumps back by more than this (smaller jumps back: hits slightly out of order)
OC_JUMP_FOR_OVERFLOW = 10_000 #50_000
# range of the raw channel numbers (6 bit ro_ch, 8 bit ch of the data word)
N_RO_CH = 2**6
N_CH = 2**8

### root file schema

# root tree name
TREE = "dumpfile_hit"

# column dtypes for this tree
SCHEMA = {
    # raw timestamp
    "tdc": DTYPES["tdc"],
    "bx": DTYPES["bx"],
    "oc": DTYPES["oc"],
    # converted timestamp
    "ts": DTYPES["ts"],
    # raw channel
    "ro_ch": DTYPES["ro_ch"],
    "ch": DTYPES["ch"],
    # referencing
    "idx": DTYPES["idx"],# referencing: number of the data word in the dumpfile, counted from 0 at the first data word of the file, (skipped words are counted, empty lines not), so the same hit has the same idx however many lines are skipped
}

