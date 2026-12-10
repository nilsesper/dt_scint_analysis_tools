###########################################
### DT CHAMBER CELLS: everything built from DT_CHAMBER (geometry/dt_chamber.py)
###########################################
# Superlayers, layers, wires and the box of every cell in the chamber frame (mm):
#     dt_cells.superlayers()             -> [1, 2, 3]
#     dt_cells.layers(sl)                -> [0, 1, 2, 3]
#     dt_cells.wires(sl, ly)             -> [min_wi, ..., max_wi]
#     dt_cells.all_cells()               -> [(sl, ly, wi), ...]
#     dt_cells.cell_box(sl, ly, wi)      -> (lower corner (x, y, z), size (x, y, z))
#     dt_cells.measured_axis(sl)         -> X for phi superlayers (wires along y), Y for the theta superlayer (wires along x)
# A cell is a box of cell_size; in a layer the cells of wires min_wi .. max_wi follow each other along the measured
# axis without gaps, the cell of wire 0 starts at cell_0 (its lower corner).

import dtscint.geometry.hardware as hardware

# axes of the chamber frame (index in (x, y, z))
X = 0
Y = 1
Z = 2

# the axis a superlayer measures, by its orientation
MEASURED_AXIS = {"phi": X, "theta": Y}

# upper limit of the wire numbers (size of arrays indexed by wire)
MAX_WIRES = 64

# -----------------------------------------

def superlayers():
    return sorted(hardware.DT_CHAMBER["sls"].keys())

def layers(sl):
    return sorted(hardware.DT_CHAMBER["sls"][sl]["lys"].keys())

def wires(sl, ly):
    layer = hardware.DT_CHAMBER["sls"][sl]["lys"][ly]
    return list(range(layer["min_wi"], layer["max_wi"] + 1))

### all cells of the chamber as list of (sl, ly, wi)
def all_cells():
    cells = []
    for sl in superlayers():
        for ly in layers(sl):
            for wi in wires(sl, ly):
                cells.append((sl, ly, wi))
    return cells

### "phi" or "theta"
def orientation(sl):
    return hardware.DT_CHAMBER["sls"][sl]["orient"]

### X or Y: the axis along which the cells of a layer follow each other
def measured_axis(sl):
    return MEASURED_AXIS[orientation(sl)]

### the box of a cell: (lower corner (x, y, z), size (x, y, z)) in mm
def cell_box(sl, ly, wi):
    superlayer = hardware.DT_CHAMBER["sls"][sl]
    size = superlayer["cell_size"]
    low = list(superlayer["lys"][ly]["cell_0"])
    axis = measured_axis(sl)
    low[axis] += wi * size[axis]
    return tuple(low), tuple(size)

### the box of a superlayer (drawing only): (lower corner (x, y, z), size (x, y, z)) in mm
def superlayer_box(sl):
    superlayer = hardware.DT_CHAMBER["sls"][sl]
    return tuple(superlayer["pos"]), tuple(superlayer["size"])