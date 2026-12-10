###########################################
### ROOT FILES: general utils
###########################################

import os
import numpy as np
import uproot

# -----------------------------------------
# general utils
# -----------------------------------------

### number of rows of a table
def number_of_rows_of(data):
    if len(data) == 0:
        return 0
    first_branch = list(data.keys())[0]
    return len(data[first_branch])

### the chunks of a tree: list of (start, stop)
def chunk_ranges(n_rows, chunk_size):
    ranges = []
    for start in range(0, n_rows, chunk_size):
        ranges.append((start, min(start + chunk_size, n_rows)))
    return ranges

### the values of a branch in a chunk as flat array (fixed-size arrays per row: all numbers), NaN / inf left out
def finite_values(array):
    values = np.asarray(array).reshape(-1)
    if values.dtype.kind == "f":
        values = values[np.isfinite(values)]
    return values
