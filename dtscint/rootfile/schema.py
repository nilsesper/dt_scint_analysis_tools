###########################################
### ROOT FILES: schema utils
###########################################

# A table is a dict {branch name: numpy array}; all arrays have the same length (one entry per row).
# In the ROOT file it is a tree with one branch per key.
#
# The structure of a tree is given by a schema: a dict {branch name: data type}, e.g.
#
#     SCHEMA = {
#         "ts": np.float64,                 # one number per row
#         "sl": np.uint8,
#         "residuals": (np.float64, (8,)),  # a fixed-size array of 8 numbers per row
#     }
#
# The schema decides which branches the tree has, in which order, and with which data type. Data written with a
# schema must have exactly these branches; every array is converted to the data type of its branch, and writing
# stops with an error if a value would change by the conversion (e.g. 2.5 into an integer branch, 300 into uint8).
#
# Not supported: strings and lists of different length per row (awkward arrays).

import os
import numpy as np
import uproot

# -----------------------------------------
# schema
# -----------------------------------------

### data type and shape per row of one branch of a schema
# np.float64 -> (dtype float64, ()),  (np.float64, (8,)) -> (dtype float64, (8,))
def branch_type(schema_entry):
    if isinstance(schema_entry, tuple):
        dtype, shape = schema_entry
        return np.dtype(dtype), tuple(shape)
    return np.dtype(schema_entry), ()

### the schema in the form uproot needs to create a tree: {branch: dtype or (dtype, shape)}
def uproot_branch_types(schema):
    types = {}
    for branch in schema:
        dtype, shape = branch_type(schema[branch])
        if shape == ():
            types[branch] = dtype
        else:
            types[branch] = (dtype, shape)
    return types

### number of rows of a table
def number_of_rows_of(data):
    if len(data) == 0:
        return 0
    first_branch = list(data.keys())[0]
    return len(data[first_branch])

### check a table against a schema and convert every array to the data type of its branch
# errors (ValueError): missing or extra branches, arrays of different lengths, wrong shape per row, values that change by the conversion
def convert_to_schema(data, schema, tree="tree"):
    missing = []
    for branch in schema:
        if branch not in data:
            missing.append(branch)
    extra = []
    for branch in data:
        if branch not in schema:
            extra.append(branch)
    if len(missing) > 0 or len(extra) > 0:
        raise ValueError(f"Tree \"{tree}\": the data does not fit the schema. Missing branches: {missing}, branches not in the schema: {extra}")

    n_rows = None
    converted = {}
    for branch in schema:
        dtype, shape = branch_type(schema[branch])
        array = np.asarray(data[branch])
        if array.shape[1:] != shape:
            raise ValueError(f"Tree \"{tree}\", branch \"{branch}\": shape per row is {array.shape[1:]}, the schema says {shape}")
        if n_rows is None:
            n_rows = len(array)
        elif len(array) != n_rows:
            raise ValueError(f"Tree \"{tree}\", branch \"{branch}\": {len(array)} rows, other branches have {n_rows}")
        new_array = array.astype(dtype)
        # the conversion must not change any value (nan stays nan)
        if not np.array_equal(new_array, array, equal_nan=np.issubdtype(dtype, np.floating)):
            raise ValueError(f"Tree \"{tree}\", branch \"{branch}\": values change when converted from {array.dtype} to {dtype} "
                             f"(e.g. fractions into an integer branch, or values outside the range of {dtype})")
        converted[branch] = new_array
    return converted