###########################################
### DT SUPERLAYER PATTERN SHAPES: the cells of the 4 hits of a pattern
###########################################
# A pattern shape gives the 4 cells (one per layer) a muon can cross in a superlayer, by the wire of every layer
# relative to the wire of layer 3 ("rel_wis"). The wires of layers 0 and 2 are half a cell to the right of the wires
# of layers 1 and 3 (in all superlayers). Cells of the shapes = O, layer 3 on top:
#
# ly  [+a]                         [-a]
# 3   | - | - | O | - | - |        | - | - | O | - | - |
# 2     | - | - | O | - | - |        | - | O | - | - | - |
# 1   | - | - | O | - | - |        | - | - | O | - | - |
# 0     | - | - | O | - | - |        | - | O | - | - | - |
#
# ly  [+b]                         [-b]
# 3   | - | - | O | - | - |        | - | - | O | - | - |
# 2     | - | O | - | - | - |        | - | - | O | - | - |
# 1   | - | - | O | - | - |        | - | - | O | - | - |
# 0     | - | - | O | - | - |        | - | O | - | - | - |
#
# ly  [+c]                         [-c]
# 3   | - | - | O | - | - |        | - | - | O | - | - |
# 2     | - | - | O | - | - |        | - | O | - | - | - |
# 1   | - | - | - | O | - |        | - | O | - | - | - |
# 0     | - | - | O | - | - |        | - | O | - | - | - |
#
# (the wider shapes +d / -d are not used: they cannot distinguish the lateralities rrll and llrr)
# Used by the pattern search (dt/sl_pattern.py) and the meantimer (dt/meantimer.py, one formula per laterality of a shape).
# Own module, so that both can import it (dt/sl_pattern.py imports dt/meantimer.py).

# -----------------------------------------
# pattern shapes
# -----------------------------------------

# pat_type = index in this list
#   "rel_wis":      wire of layer 0, 1, 2, 3 relative to the wire of layer 3
#   "lateralities": possible lateralities of the hits of layer 0, 1, 2, 3: -1 = track at smaller position than the
#                   wire (left in the sketches), +1 = larger position (right)
#   "alpha_range":  allowed track angle (rad) in the fit
SHAPES = [
    {"name": "+a", "rel_wis": [0, 0, 0, 0],
     "lateralities": [[-1, 1, -1, -1], [-1, 1, -1, 1], [1, 1, -1, -1], [1, 1, -1, 1]],      # lrll lrlr rrll rrlr
     "alpha_range": (-1.0164888305933455, 0.4939413689195812)},
    {"name": "-a", "rel_wis": [-1, 0, -1, 0],
     "lateralities": [[1, -1, 1, 1], [1, -1, 1, -1], [-1, -1, 1, 1], [-1, -1, 1, -1]],      # rlrr rlrl llrr llrl
     "alpha_range": (-0.4939413689195812, 1.0164888305933455)},
    {"name": "+b", "rel_wis": [0, 0, -1, 0],
     "lateralities": [[1, 1, 1, -1], [-1, 1, 1, -1], [-1, -1, 1, -1]],                      # rrrl lrrl llrl
     "alpha_range": (-1.0164888305933455, 0.0)},
    {"name": "-b", "rel_wis": [-1, 0, 0, 0],
     "lateralities": [[-1, -1, -1, 1], [1, -1, -1, 1], [1, 1, -1, 1]],                      # lllr rllr rrlr
     "alpha_range": (0.0, 1.0164888305933455)},
    {"name": "+c", "rel_wis": [0, 1, 0, 0],
     "lateralities": [[1, -1, -1, -1], [1, -1, -1, 1], [1, -1, 1, 1]],                      # rlll rllr rlrr
     "alpha_range": (-1.0164888305933455, 0.0)},
    {"name": "-c", "rel_wis": [-1, -1, -1, 0],
     "lateralities": [[-1, 1, 1, 1], [-1, 1, 1, -1], [-1, 1, -1, -1]],                      # lrrr lrrl lrll
     "alpha_range": (0.0, 1.0164888305933455)},
]

### name of every shape, index = pat_type
SHAPE_NAMES = []
for shape in SHAPES:
    SHAPE_NAMES.append(shape["name"])
