###########################################
### ROOT FILE FORMAT: DT SUPERLAYER FITS
###########################################
# One row per superlayer pattern (format/dt_sl_pattern.py): the straight track fitted to its 4 hits (dt/sl_fit.py), with
# the laterality of the best fit. Layer ly of the pattern is entry ly of the arrays.
# Track in the frame of the pattern: x along the measured axis of the superlayer, z up, origin at the wire of layer 3:
#     x(z) = x0 + z * tan_alpha,     ts_ly = t0 + lat_ly / v_drift * (x(z_ly) - x_wire_ly)

import numpy as np
from dtscint.format.definition import DTYPES

# root tree name
TREE = "dt_sl_fit"

# number of layers of a superlayer = length of the per-hit arrays
N_LAYERS = 4
# largest number of lateralities of a pattern shape = length of the per-laterality arrays (shapes with 3: last entry unused)
N_LATERALITIES = 4

# column dtypes for this tree
SCHEMA = {
    # fit result of the best laterality
    "fit_ok": np.uint8,                              # 1: the best laterality is within the bounds, 0: no laterality is (values: best of all)
    "lat_idx": np.uint8,                             # index of the laterality in sl_pattern_shapes.SHAPES[pat_type]["lateralities"]
    "lat": (np.int8, (N_LAYERS,)),                   # laterality of layer 0-3: -1 = track at smaller x than the wire, +1 = larger x
    "t0": np.float64,                                # arrival time of the muon (TU)
    "x0": np.float64,                                # track position at the height of the wire of layer 3, relative to this wire (mm)
    "tan_alpha": np.float64,                         # track slope dx / dz
    "chi2_ndf": np.float64,                          # chi2 / ndf, ndf = 4 hits - 3 parameters = 1
    "err_t0": np.float64,                            # uncertainty of t0 (TU)
    "err_x0": np.float64,                            # uncertainty of x0 (mm)
    "err_tan_alpha": np.float64,                     # uncertainty of tan_alpha
    "cov_t0_x0": np.float64,                         # covariances of the parameters (TU mm, TU, mm)
    "cov_t0_tan_alpha": np.float64,
    "cov_x0_tan_alpha": np.float64,
    "td": (np.float64, (N_LAYERS,)),                 # drift time ts - t0 of the hit of layer 0-3 (TU)
    "residual": (np.float64, (N_LAYERS,)),           # ts - fitted ts of the hit of layer 0-3 (TU)
    # all lateralities of the shape
    "lat_chi2_ndf": (np.float64, (N_LATERALITIES,)), # chi2 / ndf of every laterality (nan: the shape has fewer lateralities)
    "lat_ok": (np.uint8, (N_LATERALITIES,)),         # 1: this laterality is within the bounds
    "n_lat_ok": np.uint8,                            # number of lateralities within the bounds
    # fit settings
    "vd": np.float64,                                # drift velocity used in the fit (um/ns)
    # pattern (copied from the sl pattern)
    "sl": DTYPES["sl"],
    "pat_type": np.uint8,                            # index of the shape in dt/sl_pattern_shapes.py SHAPES
    "wi": (DTYPES["wi"], (N_LAYERS,)),               # wire of layer 0-3
    "ts": (DTYPES["ts"], (N_LAYERS,)),               # timestamp of the hit of layer 0-3 (TU)
    # referencing
    "idx": DTYPES["idx"],                            # row number of the fit
    "dt_sl_pattern_idx": DTYPES["idx"],              # idx of the pattern in the sl pattern file
    "dt_hit_idx": (DTYPES["idx"], (N_LAYERS,)),      # idx of the dt hit of layer 0-3 in the dt hit file
    "group_idx": DTYPES["idx"],                      # hit group of the 4 dt hits
}
