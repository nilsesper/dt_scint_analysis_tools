###########################################
### DT SUPERLAYER FITS: a straight track fitted to the 4 hits of a superlayer pattern
###########################################
# Frame of a pattern: x along the measured axis of the superlayer, z up, origin at the wire of layer 3 of the pattern.
# Assumptions (as in the master's thesis): straight track x(z) = x0 + z * tan_alpha, all hits caused at the same time t0,
# drift along x at the height of the wire with a constant drift velocity v. With the laterality lat_ly = -1 (track at
# smaller x than the wire) or +1 (larger x), the timestamp of the hit of layer ly is
#
#     ts_ly = t0 + lat_ly / v * (x0 + z_ly * tan_alpha - x_ly)          (x_ly, z_ly: position of the wire of layer ly)
#
# For a fixed laterality and v this is linear in the parameters (t0, x0, tan_alpha):
#
#     ts_ly + lat_ly * x_ly / v  =  1 * t0  +  lat_ly / v * x0  +  lat_ly * z_ly / v * tan_alpha
#
# so it is solved exactly by linear least squares (no iterations, no start values). With the same uncertainty sigma
# for all timestamps, the matrix of this linear system only depends on the shape and the laterality, so all patterns of
# one shape and laterality are fitted at once: parameters = y @ SOLVE.T with SOLVE = (A^T A)^-1 A^T, and the covariance
# sigma^2 (A^T A)^-1 is the same for all of them. ndf = 4 hits - 3 parameters = 1.
#
# Every laterality of the shape (dt/sl_pattern_shapes.py SHAPES) is fitted. A laterality is "ok" if its result is
# within the bounds of the master's thesis:
#   - x0 on the side of the layer 3 wire given by its laterality, inside the cell: -x0_tolerance <= lat_3 * x0 <= 21 mm + x0_tolerance
#   - track angle inside the range of the shape: alpha_range[0] <= arctan(tan_alpha) <= alpha_range[1]
#   - t0 between the last hit minus the largest drift time and the first hit:
#         max(ts) - t_max - t0_tolerance <= t0 <= min(ts) + t0_tolerance
# The tolerances keep the right laterality when the measured times scatter the result slightly over a bound (tracks
# close to a wire or with the largest drift time); with tolerance 0 about 1% of the right lateralities are lost already
# for a time resolution of 1.6 ns (simple simulation).
# The best laterality is the ok one with the smallest chi2 (fit_ok = 1). If no laterality is ok, the one with the smallest
# chi2 of all is stored with fit_ok = 0. (The thesis code used bounded fits instead, which move the result onto the bound
# where this code rejects the laterality.)
#
#     fits = sl_fit.fit_patterns(patterns, v_um_per_ns, ts_error_tu, t0_tolerance_tu, x0_tolerance_mm)   # patterns: {branch: array}

import numpy as np

import dtscint.dt.drift as drift
import dtscint.dt.sl_pattern_shapes as sl_pattern_shapes
import dtscint.format.dt_sl_fit as sl_fit_format
import dtscint.geometry.dt_cells as dt_cells

N_LAYERS = sl_fit_format.N_LAYERS
N_LATERALITIES = sl_fit_format.N_LATERALITIES

# layer whose wire is the origin of the frame of a pattern (the anchor layer of the pattern search)
REFERENCE_LAYER = 3

# applied error for timestamps to put into fit
DEFAULT_ERR_TS = 5 # TDC units

# applied tolerance for the sharp 0 < x0 < 21 mm bound in the fit
DEFAULT_X0_TOLERANCE = 0.5 # mm

# applied chi2 upper bound, in the cut stage
DEFAULT_FIT_CHI2_TOLERANCE = 20 # chi2/ndf

# -----------------------------------------
# geometry of a pattern
# -----------------------------------------

### positions of the wires of the 4 cells of a shape in the frame of the pattern: (x_wire, z_wire), arrays of 4 (mm)
# The wires of a layer have a constant distance, so this does not depend on which wire of layer 3 the pattern has.
def shape_frame(sl, shape):
    wires_3 = dt_cells.wires(sl, REFERENCE_LAYER)
    reference_wi = wires_3[len(wires_3) // 2]   # a wire in the middle, so the wires of all layers exist
    x_3, z_3 = dt_cells.wire_position(sl, REFERENCE_LAYER, reference_wi)
    x_wire = np.zeros(N_LAYERS)
    z_wire = np.zeros(N_LAYERS)
    for ly in range(N_LAYERS):
        x, z = dt_cells.wire_position(sl, ly, reference_wi + shape["rel_wis"][ly])
        x_wire[ly] = x - x_3
        z_wire[ly] = z - z_3
    return x_wire, z_wire

# -----------------------------------------
# fit of one laterality
# -----------------------------------------

### fit of all patterns of one shape with one laterality
# ts_rel: (n, 4) timestamps minus a time per pattern (TU, float), lat: 4 lateralities, x_wire / z_wire: shape_frame,
# v: drift velocity (mm / TU), ts_error_tu: uncertainty of every timestamp (TU)
# returns {"t0_rel", "x0", "tan_alpha", "chi2_ndf", "residual" (n, 4), "covariance" (3, 3)}; t0_rel in the time of ts_rel
def fit_laterality(ts_rel, lat, x_wire, z_wire, v, ts_error_tu):
    lat = np.asarray(lat, dtype=np.float64)
    # linear system: y = A @ (t0, x0, tan_alpha)
    matrix = np.zeros((N_LAYERS, 3))
    matrix[:, 0] = 1
    matrix[:, 1] = lat / v
    matrix[:, 2] = lat * z_wire / v
    y = ts_rel + lat * x_wire / v                       # (n, 4)

    normal_inverse = np.linalg.inv(matrix.T @ matrix)   # (A^T A)^-1
    solve = normal_inverse @ matrix.T                   # (3, 4)
    parameters = y @ solve.T                            # (n, 3)
    residual = y - parameters @ matrix.T                # (n, 4) = ts - fitted ts
    ndf = N_LAYERS - 3
    chi2_ndf = np.sum((residual / ts_error_tu) ** 2, axis=1) / ndf

    result = {}
    result["t0_rel"] = parameters[:, 0]
    result["x0"] = parameters[:, 1]
    result["tan_alpha"] = parameters[:, 2]
    result["chi2_ndf"] = chi2_ndf
    result["residual"] = residual
    result["covariance"] = ts_error_tu ** 2 * normal_inverse
    return result

### True for the fits of one laterality which are within the bounds (see top of the file)
# ts_rel: (n, 4) as for fit_laterality, t_max_tu: largest drift time (TU)
def within_bounds(fit, ts_rel, lat, shape, t_max_tu, t0_tolerance_tu, x0_tolerance_mm):
    x0_side = lat[REFERENCE_LAYER] * fit["x0"]   # distance from the wire on the side of the laterality
    x0_ok = (x0_side >= -x0_tolerance_mm) & (x0_side <= drift.MAX_DRIFT_DISTANCE_MM + x0_tolerance_mm)
    alpha = np.arctan(fit["tan_alpha"])
    alpha_ok = (alpha >= shape["alpha_range"][0]) & (alpha <= shape["alpha_range"][1])
    t0_ok = ((fit["t0_rel"] >= np.max(ts_rel, axis=1) - t_max_tu - t0_tolerance_tu)
             & (fit["t0_rel"] <= np.min(ts_rel, axis=1) + t0_tolerance_tu))
    return x0_ok & alpha_ok & t0_ok

# -----------------------------------------
# fit of the patterns
# -----------------------------------------

### fit every pattern with every laterality of its shape and keep the best one
# patterns: {branch: array} with "sl", "pat_type", "wi", "ts", "idx", "dt_hit_idx", "group_idx" (format/dt_sl_pattern.py)
# v_um_per_ns: drift velocity, ts_error_tu: uncertainty of every timestamp, t0_tolerance_tu / x0_tolerance_mm: margins
# of the t0 / x0 bounds; returns {branch: array} with the branches of format/dt_sl_fit.py except "idx" (set by the caller)
def fit_patterns(patterns, v_um_per_ns, ts_error_tu, t0_tolerance_tu, x0_tolerance_mm):
    n = len(patterns["pat_type"])
    v = drift.velocity_mm_per_tu(v_um_per_ns)
    t_max_tu = drift.max_drift_time_tu(v_um_per_ns)
    ts = patterns["ts"].astype(np.int64)
    # timestamps relative to the hit of layer 3, as float (the absolute timestamps are too large for exact float sums)
    ts_reference = ts[:, REFERENCE_LAYER]
    ts_rel = (ts - ts_reference[:, None]).astype(np.float64)

    # results of every laterality: [pattern, laterality]
    lat_t0_rel = np.full((n, N_LATERALITIES), np.nan)
    lat_x0 = np.full((n, N_LATERALITIES), np.nan)
    lat_tan_alpha = np.full((n, N_LATERALITIES), np.nan)
    lat_chi2_ndf = np.full((n, N_LATERALITIES), np.nan)
    lat_ok = np.zeros((n, N_LATERALITIES), dtype=bool)
    lat_residual = np.full((n, N_LATERALITIES, N_LAYERS), np.nan)
    lat_covariance = np.full((n, N_LATERALITIES, 3, 3), np.nan)

    for sl in dt_cells.superlayers():
        for pat_type, shape in enumerate(sl_pattern_shapes.SHAPES):
            rows = np.flatnonzero((patterns["sl"] == sl) & (patterns["pat_type"] == pat_type))
            if len(rows) == 0:
                continue
            x_wire, z_wire = shape_frame(sl, shape)
            for k, lat in enumerate(shape["lateralities"]):
                fit = fit_laterality(ts_rel[rows], lat, x_wire, z_wire, v, ts_error_tu)
                lat_t0_rel[rows, k] = fit["t0_rel"]
                lat_x0[rows, k] = fit["x0"]
                lat_tan_alpha[rows, k] = fit["tan_alpha"]
                lat_chi2_ndf[rows, k] = fit["chi2_ndf"]
                lat_ok[rows, k] = within_bounds(fit, ts_rel[rows], lat, shape, t_max_tu, t0_tolerance_tu, x0_tolerance_mm)
                lat_residual[rows, k] = fit["residual"]
                lat_covariance[rows, k] = fit["covariance"]

    # best laterality: smallest chi2 of the ok ones; without any ok one: smallest chi2 of all
    n_lat_ok = np.sum(lat_ok, axis=1)
    chi2_of_ok = np.where(lat_ok, lat_chi2_ndf, np.inf)
    chi2_of_all = np.where(np.isnan(lat_chi2_ndf), np.inf, lat_chi2_ndf)
    best = np.where(n_lat_ok > 0, np.argmin(chi2_of_ok, axis=1), np.argmin(chi2_of_all, axis=1))
    rows = np.arange(n)

    fits = {}
    fits["fit_ok"] = (n_lat_ok > 0).astype(np.uint8)
    fits["lat_idx"] = best.astype(np.uint8)
    fits["lat"] = np.zeros((n, N_LAYERS), dtype=np.int8)
    for pat_type, shape in enumerate(sl_pattern_shapes.SHAPES):
        for k, lat in enumerate(shape["lateralities"]):
            fits["lat"][(patterns["pat_type"] == pat_type) & (best == k)] = lat
    t0_rel = lat_t0_rel[rows, best]
    fits["t0"] = ts_reference + t0_rel
    fits["x0"] = lat_x0[rows, best]
    fits["tan_alpha"] = lat_tan_alpha[rows, best]
    fits["chi2_ndf"] = lat_chi2_ndf[rows, best]
    covariance = lat_covariance[rows, best]
    fits["err_t0"] = np.sqrt(covariance[:, 0, 0])
    fits["err_x0"] = np.sqrt(covariance[:, 1, 1])
    fits["err_tan_alpha"] = np.sqrt(covariance[:, 2, 2])
    fits["cov_t0_x0"] = covariance[:, 0, 1]
    fits["cov_t0_tan_alpha"] = covariance[:, 0, 2]
    fits["cov_x0_tan_alpha"] = covariance[:, 1, 2]
    fits["td"] = ts_rel - t0_rel[:, None]
    fits["residual"] = lat_residual[rows, best]
    fits["lat_chi2_ndf"] = lat_chi2_ndf
    fits["lat_ok"] = lat_ok.astype(np.uint8)
    fits["n_lat_ok"] = n_lat_ok.astype(np.uint8)
    fits["vd"] = np.full(n, float(v_um_per_ns))
    # pattern
    fits["sl"] = patterns["sl"]
    fits["pat_type"] = patterns["pat_type"]
    fits["wi"] = patterns["wi"]
    fits["ts"] = patterns["ts"]
    fits["dt_sl_pattern_idx"] = patterns["idx"]
    fits["dt_hit_idx"] = patterns["dt_hit_idx"]
    fits["group_idx"] = patterns["group_idx"]
    return fits

# -----------------------------------------
# cut on the fits
# -----------------------------------------

### True for the fits which pass the cut: a laterality within the bounds (fit_ok = 1) and chi2 / ndf < max_chi2_ndf
def passes_chi2_cut(fits, max_chi2_ndf=DEFAULT_FIT_CHI2_TOLERANCE):
    return (fits["fit_ok"] == 1) & (fits["chi2_ndf"] < max_chi2_ndf)



