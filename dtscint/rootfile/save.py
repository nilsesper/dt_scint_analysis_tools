###########################################
### ROOT FILES: write tables with uproot (no PyROOT)
###########################################

# A table is a dict {branch name: numpy array}; all arrays have the same length (one entry per row).
# In the ROOT file it is a tree with one branch per key.
#
# Writing a whole table at once:
#     root.write_tree("hits.root", "dt_hits", data, HITS_SCHEMA)
#
# Writing in pieces (e.g. chunk by chunk), several trees into one file:
#     with root.RootWriter("hits.root") as output:
#         output.create_tree("dt_hits", HITS_SCHEMA)
#         for chunk in chunks:
#             output.append("dt_hits", chunk)        # appended at the end of the tree
#
# Not supported: strings and lists of different length per row (awkward arrays).

import os
import numpy as np
import uproot


from dtscint.rootfile.schema import uproot_branch_types, convert_to_schema
from dtscint.rootfile.utils import number_of_rows_of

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
        self.file = uproot.recreate(path, compression=uproot.LZ4(1))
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

    ### a 1d histogram (TH1D) with fixed or variable bin edges; underflow / overflow are stored in the ROOT flow bins
    def write_histogram(self, name, counts, edges, underflow=0, overflow=0, title=""):
        counts = np.asarray(counts, dtype=np.float64)
        edges = np.asarray(edges, dtype=np.float64)
        if len(counts) != len(edges) - 1:
            raise ValueError(f"Histogram \"{name}\": {len(counts)} bin contents for {len(edges)} edges")
        contents = np.concatenate(([underflow], counts, [overflow])).astype(np.float64)  # ROOT stores the flow bins as well
        centers = (edges[:-1] + edges[1:]) / 2
        x_axis = uproot.writing.identify.to_TAxis(fName="xaxis", fTitle="", fNbins=len(counts), fXmin=edges[0], fXmax=edges[-1],
                                                  fXbins=edges)
        histogram = uproot.writing.identify.to_TH1x(
            fName=name, fTitle=title, data=contents, fEntries=float(np.sum(contents)),
            fTsumw=float(np.sum(counts)), fTsumw2=float(np.sum(counts)), fTsumwx=float(np.sum(counts * centers)),
            fTsumwx2=float(np.sum(counts * centers**2)), fSumw2=contents.copy(), fXaxis=x_axis)
        self.file[name] = histogram

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

### write one table as a new file (an existing file is replaced)
def write_tree(path, tree, data, schema):
    with RootWriter(path) as output:
        output.create_tree(tree, schema)
        output.append(tree, data)

