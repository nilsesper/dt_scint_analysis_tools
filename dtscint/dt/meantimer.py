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
# Every laterality of a shape (dt/sl_pattern.py SHAPES) has its own formula, written out below (edit them to try other
# combinations). Several lateralities of a shape can have the same expected D, so D alone does not always tell the
# laterality.

import numpy as np

import dtscint.dt.drift as drift
import dtscint.dt.sl_pattern as sl_pattern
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

# -----------------------------------------
# matching the expected value
# -----------------------------------------

### size of the coefficients of a formula relative to the simple one ((1, 2, 1) - (1, 2, 1) = 1, 1, -1, -1 for ts_0..ts_3):
# the uncertainty of D grows with it, so the tolerance is scaled with it
def formula_scale(formula):
    a, b = formula["A"], formula["B"]
    coefficients_of_ts = np.array([a[0], a[1] - b[0], a[2] - b[1], -b[2]], dtype=np.float64)
    return np.linalg.norm(coefficients_of_ts) / 2

### per pattern: True if one of the formulas of its shape gives |D - expected - shift| < tolerance (both scaled with
# formula_scale); ts: shape (n_patterns, 4), pat_type: (n_patterns), tolerance_tu and shift_tu in TU
# (shift_tu != 0: window away from the expected value, to count the patterns which match by chance)
def matches_expected(ts, pat_type, tolerance_tu, shift_tu=0):
    matches = np.zeros(len(pat_type), dtype=bool)
    for k in range(len(sl_pattern.SHAPES)):
        of_shape = pat_type == k
        if not np.any(of_shape):
            continue
        matches_shape = np.zeros(np.count_nonzero(of_shape), dtype=bool)
        for formula in MEANTIMER_FORMULAS[sl_pattern.SHAPES[k]["name"]]:
            scale = formula_scale(formula)
            residual = meantimer_difference(ts[of_shape], formula) - expected_value(formula) - shift_tu * scale
            matches_shape |= np.abs(residual) < tolerance_tu * scale
        matches[of_shape] = matches_shape
    return matches

