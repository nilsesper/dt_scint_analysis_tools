###############################
### DT CHAMBER GEOMETRY
###############################

# Chamber frame (mm): x is measured by the phi superlayers (their wires run along y), y by the theta superlayer (wires along x), z points up from SL 1 to SL 3.
# Shifted so that the lower corner of cell 0 of SL 1 layer 0 is at about (0, 0, 0).
# A cell is a box of cell_size; in a layer the cells of wires min_wi .. max_wi follow each other along the measured axis, without gaps, starting with the cell of wire 0 at cell_0 (its lower corner).
DT_CHAMBER = {
    "name": "MB1 (CMSSW: wheel 0, sector 4)",
    "pos": (-18.2, -56.5, -44.75),  # lower corner of the chamber box (drawing only)
    "size": (2180, 2511, 362),
    "sls": {
        1: {
            "orient": "phi",
            "pos": (-34.2, -56.5, -0.75),  # lower corner of the superlayer box (drawing only)
            "size": (2126.4, 2511, 53.5),
            "cell_size": (42, 2398, 13),  # (x, y, z)
            "lys": {
                0: {"min_wi": 0, "max_wi": 48, "cell_0": (0.0, 0.05, -0.05)},
                1: {"min_wi": 0, "max_wi": 49, "cell_0": (-21.0, 0.05, 12.95)},
                2: {"min_wi": 0, "max_wi": 48, "cell_0": (0.0, 0.05, 25.95)},
                3: {"min_wi": 1, "max_wi": 48, "cell_0": (-21.0, 0.05, 38.95)},
            },
        },
        2: {
            "orient": "theta",
            "pos": (-35.0, -32.2, 180.75),  # lower corner of the superlayer box (drawing only)
            "size": (2170, 2462.4, 53.5),
            "cell_size": (2057, 42, 13),  # (x, y, z)
            "lys": {
                0: {"min_wi": 0, "max_wi": 56, "cell_0": (21.55, 2.0, 181.45)},
                1: {"min_wi": 0, "max_wi": 57, "cell_0": (21.55, -19.0, 194.45)},
                2: {"min_wi": 0, "max_wi": 56, "cell_0": (21.55, 2.0, 207.45)},
                3: {"min_wi": 1, "max_wi": 56, "cell_0": (21.55, -19.0, 220.45)},
            },
        },
        3: {
            "orient": "phi",
            "pos": (-13.2, -56.5, 234.25),  # lower corner of the superlayer box (drawing only)
            "size": (2126.4, 2511, 53.5),
            "cell_size": (42, 2398, 13),  # (x, y, z)
            "lys": {
                0: {"min_wi": 0, "max_wi": 48, "cell_0": (21.0, 0.05, 234.95)},
                1: {"min_wi": 0, "max_wi": 49, "cell_0": (0.0, 0.05, 247.95)},
                2: {"min_wi": 0, "max_wi": 48, "cell_0": (21.0, 0.05, 260.95)},
                3: {"min_wi": 1, "max_wi": 48, "cell_0": (0.0, 0.05, 273.95)},
            },
        },
    },
}

