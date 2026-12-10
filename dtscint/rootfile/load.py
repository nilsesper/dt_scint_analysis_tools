###########################################
### ROOT FILES: read tables with uproot (no PyROOT)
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
# Reading:
#     data = root.read_tree("hits.root", "dt_hits")                          # all branches, all rows
#     data = root.read_tree("hits.root", "dt_hits", branches=["ts", "sl"])   # only some branches
#     data = root.read_tree("hits.root", "dt_hits", start=0, stop=1000)      # only rows 0 ... 999
#     data = root.read_tree("hits.root", "dt_hits", schema=HITS_SCHEMA)      # the branches of the schema, with a check
#                                                                            # that the file has them with these types
# Looking into a file:
#     root.tree_names(path), root.number_of_rows(path, tree), root.schema_of_tree(path, tree)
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

# -----------------------------------------
# writing
# -----------------------------------------

### an open ROOT file for writing; creates the directory if needed and replaces an existing file
# Use it with "with", then the file is closed at the end (also after an error):
#     with RootWriter(path) as output:
#         output.create_tree("tree", SCHEMA)
#         output.append("tree", data)
class RootWriter:

    def __init__(self, path):
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        self.path = path
        self.file = uproot.recreate(path)
        self.schemas = {}  # {tree name: schema} of the trees created so far

    ### create an empty tree with the branches and data types of the schema
    def create_tree(self, tree, schema):
        if tree in self.schemas:
            raise ValueError(f"Tree \"{tree}\" already exists in {self.path}")
        if len(schema) == 0:
            raise ValueError(f"Tree \"{tree}\": the schema has no branches")
        self.file.mktree(tree, uproot_branch_types(schema))
        self.schemas[tree] = schema

    ### append rows at the end of a tree (checked and converted with the schema of the tree)
    def append(self, tree, data):
        if tree not in self.schemas:
            raise KeyError(f"Tree \"{tree}\" has not been created in {self.path}, call create_tree first")
        converted = convert_to_schema(data, self.schemas[tree], tree)
        if number_of_rows_of(converted) > 0:
            self.file[tree].extend(converted)

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

### write one table as a new file (an existing file is replaced)
def write_tree(path, tree, data, schema):
    with RootWriter(path) as output:
        output.create_tree(tree, schema)
        output.append(tree, data)

# -----------------------------------------
# reading
# -----------------------------------------

### check if input file path exists as file
def check_input_file(path):
    if path is None:
        raise ValueError("Missing input file path.")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Input file not found: {path}")

### return tree names
def tree_names(path):
    check_input_file(path)
    names = []
    with uproot.open(path) as f:
        classnames = f.classnames()
        for key in classnames:
            if classnames[key].startswith("TTree"):
                names.append(key.split(";")[0])
    return names

### get number of rows of a tree in a file
def number_of_rows(path, tree):
    check_input_file(path)
    with uproot.open(path) as f:
        check_tree(f, path, tree)
        return f[tree].num_entries

### the schema of a tree in a file: {branch: dtype} or {branch: (dtype, shape)}
def schema_of_tree(path, tree):
    check_input_file(path)
    schema = {}
    with uproot.open(path) as f:
        check_tree(f, path, tree)
        for branch in f[tree].keys():
            file_dtype = np.dtype(f[tree][branch].interpretation.from_dtype)
            dtype = file_dtype.base.newbyteorder("=")  # ROOT stores big endian; report the normal (native) type
            if file_dtype.shape == ():
                schema[branch] = dtype
            else:
                schema[branch] = (dtype, file_dtype.shape)
    return schema

### check if tree name exists, if not raise error
def check_tree(f, path, tree):
    if tree not in f:
        raise KeyError(f"Tree \"{tree}\" not found in {path}")

### read rows start ... stop - 1 of a tree (default: all rows) as {branch: numpy array}
# branches: only these branches (default: all)
# schema:   only the branches of the schema; stops with an error if the file does not have them with these data types
def read_tree(path, tree, branches=None, start=None, stop=None, schema=None):
    check_input_file(path)
    if schema is not None:
        if branches is not None:
            raise ValueError("Give either branches or schema, not both")
        check_schema_of_file(path, tree, schema)
        branches = list(schema.keys())
    with uproot.open(path) as f:
        check_tree(f, path, tree)
        if branches is not None:
            for branch in branches:
                if branch not in f[tree].keys():
                    raise KeyError(f"Branch \"{branch}\" not found in tree \"{tree}\" of {path}")
        data = f[tree].arrays(branches, entry_start=start, entry_stop=stop, library="np")
    # ROOT stores big endian numbers: convert to normal (native) numpy arrays, in the order of the branches asked for
    if branches is None:
        branches = list(data.keys())
    native = {}
    for branch in branches:
        array = data[branch]
        if not array.dtype.isnative:
            array = array.astype(array.dtype.newbyteorder("="))
        native[branch] = array
    return native

### stop with an error if the tree in the file does not have the branches of the schema with the same data types
def check_schema_of_file(path, tree, schema):
    file_schema = schema_of_tree(path, tree)
    problems = []
    for branch in schema:
        if branch not in file_schema:
            problems.append(f"\"{branch}\" missing")
            continue
        expected = branch_type(schema[branch])
        found = branch_type(file_schema[branch])
        if expected != found:
            problems.append(f"\"{branch}\": {found[0]}{list(found[1]) if found[1] else ''} in the file, "
                            f"{expected[0]}{list(expected[1]) if expected[1] else ''} in the schema")
    if len(problems) > 0:
        raise ValueError(f"Tree \"{tree}\" of {path} does not match the schema: " + "; ".join(problems))