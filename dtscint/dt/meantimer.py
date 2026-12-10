###########################################
### MEANTIMER: t0-independent combinations of the hit times of a pattern
###########################################
# For a straight track through three consecutive layers a, b, c, the drift times t_i fulfil
#
#     lat_a * t_a - 2 * lat_b * t_b + lat_c * t_c = (2 * h_b - h_a - h_c) / v_d
#
# (lat_i = +1: track right of the wire, -1: left; h_i: wire position). With the timestamps ts_i = t0 + t_i, the
# meantimer MT = c_a * ts_a + c_b * ts_b + c_c * ts_c is (c_a + c_b + c_c) * t0 + a constant for a straight track.
# Three kinds of triplets occur:
#     lateralities alternating (l r l):            (1, 2, 1),    factor of t0: 4
#     one change between two layers (r r l, ...):  (+-1, 2, -+1), factor of t0: 2
#     all on one side (r r r):                      (1, -2, 1),   factor of t0: 0 (t0-free alone)
#
# A pattern has two triplets: A = layers (0, 1, 2) and B = layers (1, 2, 3). If the coefficients of both triplets have
# the same sum, t0 cancels in D = MT_A - MT_B, and D is a constant for a straight track with these lateralities
# ("expected_t_max", in units of T_max = drift time of half a cell). To get the same sum, a triplet with factor 2 next
# to one with factor 4 is written x 2; next to a t0-free triplet, the other triplet gets (0, 0, 0).
#
# Every laterality of a shape (dt/sl_pattern_shapes.py SHAPES) has its own formula, written out below (edit them to try other
# combinations). Several lateralities of a shape can have the same expected D, so D alone does not always tell the
# laterality.

import numpy as np
import scipy.optimize as scipy_optimize

import dtscint.dt.drift as drift
import dtscint.dt.sl_pattern_shapes as sl_pattern_shapes
import dtscint.format.timestamp as timestamp_format

# per pattern shape: one formula per laterality (layer 0-3, l = left, r = right of the wire)
#   "A": coefficients of (ts_0, ts_1, ts_2), "B": coefficients of (ts_1, ts_2, ts_3), D = MT_A - MT_B
MEANTIMER_FORMULAS = {
    "+a": [
        {"lateralities": "lrll", "A": (1, 2, 1),   "B": (2, 4, -2),  "expected_t_max": -2},
        {"lateralities": "lrlr", "A": (1, 2, 1),   "B": (1, 2, 1),   "expected_t_max": 0},
        {"lateralities": "rrll", "A": (-1, 2, 1),  "B": (1, 2, -1),  "expected_t_max": 0},
        {"lateralities": "rrlr", "A": (-2, 4, 2),  "B": (1, 2, 1),   "expected_t_max": 2},
    ],
    "-a": [
        {"lateralities": "rlrr", "A": (1, 2, 1),   "B": (2, 4, -2),  "expected_t_max": -2},
        {"lateralities": "rlrl", "A": (1, 2, 1),   "B": (1, 2, 1),   "expected_t_max": 0},
        {"lateralities": "llrr", "A": (-1, 2, 1),  "B": (1, 2, -1),  "expected_t_max": 0},
        {"lateralities": "llrl", "A": (-2, 4, 2),  "B": (1, 2, 1),   "expected_t_max": 2},
    ],
    "+b": [
        {"lateralities": "rrrl", "A": (1, -2, 1),  "B": (0, 0, 0),   "expected_t_max": 0},
        {"lateralities": "lrrl", "A": (1, 2, -1),  "B": (-1, 2, 1),  "expected_t_max": -2},
        {"lateralities": "llrl", "A": (-2, 4, 2),  "B": (1, 2, 1),   "expected_t_max": -2},
    ],
    "-b": [
        {"lateralities": "lllr", "A": (-1, 2, -1), "B": (0, 0, 0),   "expected_t_max": 0},
        {"lateralities": "rllr", "A": (1, 2, -1),  "B": (-1, 2, 1),  "expected_t_max": -2},
        {"lateralities": "rrlr", "A": (-2, 4, 2),  "B": (1, 2, 1),   "expected_t_max": -2},
    ],
    "+c": [
        {"lateralities": "rlll", "A": (0, 0, 0),   "B": (-1, 2, -1), "expected_t_max": 0},
        {"lateralities": "rllr", "A": (1, 2, -1),  "B": (-1, 2, 1),  "expected_t_max": 2},
        {"lateralities": "rlrr", "A": (1, 2, 1),   "B": (2, 4, -2),  "expected_t_max": 2},
    ],
    "-c": [
        {"lateralities": "lrrr", "A": (0, 0, 0),   "B": (1, -2, 1),  "expected_t_max": 0},
        {"lateralities": "lrrl", "A": (1, 2, -1),  "B": (-1, 2, 1),  "expected_t_max": 2},
        {"lateralities": "lrll", "A": (1, 2, 1),   "B": (2, 4, -2),  "expected_t_max": 2},
    ],
}

# drift time of half a cell (TU)
T_MAX_TU = drift.MAX_DRIFT_DISTANCE_MM * 1e3 / drift.DRIFT_VELOCITY_UM_PER_NS / timestamp_format.TU_NS

# upper threshold for |best_data_delta_MT - expected_delta_MT|, to reject random patterns
DELTA_MT_CUT = 38 # TU

# -----------------------------------------

### meantimer of three consecutive layers: c_a * ts_a + c_b * ts_b + c_c * ts_c (arrays or numbers)
def meantimer(ts_a, ts_b, ts_c, coefficients):
    return coefficients[0] * ts_a + coefficients[1] * ts_b + coefficients[2] * ts_c

### D = MT_A - MT_B of patterns with one formula (an entry of MEANTIMER_FORMULAS); ts: shape (n_patterns, 4), TU
def meantimer_difference(ts, formula):
    if sum(formula["A"]) != sum(formula["B"]):
        raise ValueError(f"Meantimer formula {formula['lateralities']}: the coefficients of A and B need the same sum, "
                         f"otherwise t0 does not cancel")
    ts = ts.astype(np.int64)
    meantimer_a = meantimer(ts[:, 0], ts[:, 1], ts[:, 2], formula["A"])
    meantimer_b = meantimer(ts[:, 1], ts[:, 2], ts[:, 3], formula["B"])
    return meantimer_a - meantimer_b

### expected D (TU) of a formula for a straight track
def expected_value(formula):
    return formula["expected_t_max"] * T_MAX_TU

### expected D (TU) of every formula of a shape: the calibrated peaks if given (peaks = {shape name: [peak per formula]} of
# one superlayer, see peaks_from_calibration), otherwise the nominal values (expected_value)
def expected_values_of_shape(shape_name, peaks=None):
    if peaks is not None:
        return peaks[shape_name]
    values = []
    for formula in MEANTIMER_FORMULAS[shape_name]:
        values.append(expected_value(formula))
    return values

# -----------------------------------------
# matching the expected value
# -----------------------------------------

### size of the coefficients of a formula relative to the simple one ((1, 2, 1) - (1, 2, 1) = 1, 1, -1, -1 for ts_0..ts_3):
# the uncertainty of D grows with it, so the tolerance is scaled with it
def formula_scale(formula):
    a, b = formula["A"], formula["B"]
    coefficients_of_ts = np.array([a[0], a[1] - b[0], a[2] - b[1], -b[2]], dtype=np.float64)
    return np.linalg.norm(coefficients_of_ts) / 2

### per pattern: the formula of its shape with the smallest |D - expected| / formula_scale, and this residual
# ts: shape (n_patterns, 4) (TU), pat_type: (n_patterns) (index in dt/sl_pattern_shapes.py SHAPES)
# returns (formula: index in MEANTIMER_FORMULAS[shape name], residual: (D - expected) / formula_scale in ns, signed)
# peaks: calibrated peaks of one superlayer (expected_values_of_shape), None: nominal expected values
def best_formula(ts, pat_type, peaks=None):
    formula_index = np.zeros(len(pat_type), dtype=np.int64)
    residual_ns = np.full(len(pat_type), np.inf)
    for k, shape_name in enumerate(sl_pattern_shapes.SHAPE_NAMES):
        of_shape = np.flatnonzero(pat_type == k)
        if len(of_shape) == 0:
            continue
        expected = expected_values_of_shape(shape_name, peaks)
        for i, formula in enumerate(MEANTIMER_FORMULAS[shape_name]):
            residual = (meantimer_difference(ts[of_shape], formula) - expected[i]) / formula_scale(formula)
            residual = residual * timestamp_format.TU_NS
            better = np.abs(residual) < np.abs(residual_ns[of_shape])
            formula_index[of_shape[better]] = i
            residual_ns[of_shape[better]] = residual[better]
    return formula_index, residual_ns

### per pattern: True if one of the formulas of its shape gives |D - expected - shift| < tolerance (both scaled with
# formula_scale); ts: shape (n_patterns, 4), pat_type: (n_patterns) (index in dt/sl_pattern_shapes.py SHAPES),
# tolerance_tu and shift_tu in TU (shift_tu != 0: window away from the expected value, to count chance matches)
# peaks: calibrated peaks of one superlayer (expected_values_of_shape), None: nominal expected values
def matches_expected(ts, pat_type, tolerance_tu, shift_tu=0, peaks=None):
    matches = np.zeros(len(pat_type), dtype=bool)
    for k, shape_name in enumerate(sl_pattern_shapes.SHAPE_NAMES):
        of_shape = pat_type == k
        if not np.any(of_shape):
            continue
        matches_shape = np.zeros(np.count_nonzero(of_shape), dtype=bool)
        expected = expected_values_of_shape(shape_name, peaks)
        for i, formula in enumerate(MEANTIMER_FORMULAS[shape_name]):
            scale = formula_scale(formula)
            residual = meantimer_difference(ts[of_shape], formula) - expected[i] - shift_tu * scale
            matches_shape |= np.abs(residual) < tolerance_tu * scale
        matches[of_shape] = matches_shape
    return matches

# -----------------------------------------
# calibration: peak positions from the data
# -----------------------------------------
# The peaks of the formulas with expected_t_max != 0 depend on the drift velocity and the x-t relation, so they are not
# exactly at the nominal values. D of every formula is histogrammed (per superlayer and shape) and its peak is fitted with
# a gaussian on a linear background (fit_peak, dt_sl_pattern-to-dt_mt_calibration.py); the fitted peaks
# (format/dt_mt_calibration.py) are then used instead of the nominal expected values.

### gaussian on a linear background
def gauss_linear(x, amplitude, mean, sigma, offset, slope):
    return amplitude * np.exp(-0.5 * ((x - mean) / sigma) ** 2) + offset + slope * (x - mean)

### position and width of the peak of a histogram of D (centers, counts) near start_tu, all in TU
# 1. the highest bin within search_tu around start_tu, 2. fit of gauss_linear within fit_tu around this bin
# returns (mean_tu, sigma_tu, n_in_fit, ok); ok = False: no entries or the fit failed (then mean_tu = highest bin, sigma_tu = nan)
def fit_peak(centers, counts, start_tu, search_tu, fit_tu):
    in_search = np.abs(centers - start_tu) < search_tu
    if np.sum(counts[in_search]) == 0:
        return start_tu, np.nan, 0, False
    maximum_tu = centers[in_search][np.argmax(counts[in_search])]

    in_fit = np.abs(centers - maximum_tu) < fit_tu
    x = centers[in_fit]
    y = counts[in_fit].astype(np.float64)
    n_in_fit = int(np.sum(y))
    errors = np.sqrt(np.maximum(y, 1))
    start = [np.max(y) - np.min(y), maximum_tu, fit_tu / 4, np.min(y), 0]
    lower = [0, maximum_tu - fit_tu, 0.1, -np.inf, -np.inf]
    upper = [np.inf, maximum_tu + fit_tu, fit_tu, np.inf, np.inf]
    try:
        parameters, _ = scipy_optimize.curve_fit(gauss_linear, x, y, p0=start, sigma=errors, bounds=(lower, upper))
    except (RuntimeError, ValueError):
        return maximum_tu, np.nan, n_in_fit, False
    return parameters[1], parameters[2], n_in_fit, True

### the peaks of a calibration table (format/dt_mt_calibration.py, read with root_load.read_tree) as
# {sl: {shape name: [peak (TU) per formula]}}, for best_formula / matches_expected (peaks[sl]);
# formulas without a good fit (fit_ok = 0) keep their nominal expected value
def peaks_from_calibration(calibration):
    peaks = {}
    for row in range(len(calibration["sl"])):
        sl = int(calibration["sl"][row])
        if sl not in peaks:
            peaks[sl] = {}
            for name in sl_pattern_shapes.SHAPE_NAMES:
                peaks[sl][name] = expected_values_of_shape(name)
        if calibration["fit_ok"][row] == 1:
            shape_name = sl_pattern_shapes.SHAPE_NAMES[int(calibration["pat_type"][row])]
            peaks[sl][shape_name][int(calibration["formula"][row])] = float(calibration["peak_tu"][row])
    return peaks
