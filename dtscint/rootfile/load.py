###########################################
### ROOT FILES: read tables with uproot (no PyROOT)
###########################################

# A table is a dict {branch name: numpy array}; all arrays have the same length (one entry per row).
# In the ROOT file it is a tree with one branch per key.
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

from dtscint.rootfile.schema import branch_type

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

### names of the 1d histograms (TH1) in a file
def histogram_names(path):
    check_input_file(path)
    names = []
    with uproot.open(path) as f:
        classnames = f.classnames()
        for key in classnames:
            if classnames[key].startswith("TH1"):
                names.append(key.split(";")[0])
    return names

### a 1d histogram (TH1) of a file: (counts, edges, underflow, overflow, title)
def read_histogram(path, name):
    check_input_file(path)
    with uproot.open(path) as f:
        if name not in f:
            raise KeyError(f"Histogram \"{name}\" not found in {path}")
        histogram = f[name]
        contents = histogram.values(flow=True)
        edges = histogram.axis().edges()
        title = histogram.member("fTitle").split(";")[0]  # "title;x axis;y axis" -> title
    return contents[1:-1], edges, contents[0], contents[-1], title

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

