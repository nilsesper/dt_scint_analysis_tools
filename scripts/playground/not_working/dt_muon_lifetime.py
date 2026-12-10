#################################################################
### muon lifetime with stopping muons, with systematic checks
#
# 1. stopping muon candidates:
#    a sl fit in the top phi superlayer (sl 3), whose track, extrapolated down, crosses the bottom phi superlayer
#    (sl 1) inside its acceptance and through live cells, but leaves no hit there
#    -> the muon stopped between the two superlayers (theta superlayer, honeycomb, aluminium plates)
#    The sl fits of one muon (different lateralities) are grouped in time, the fit with the best chi2/ndf is kept.
#    The phi superlayers do not measure y: a muon leaving the chamber through the wire ends between sl 3 and sl 1 would
#    look like a stopping muon. Therefore a theta superlayer fit at the same time is required, and the track, extrapolated
#    in y, must cross the bottom superlayer inside the wire length (switch off with --no_theta).
# 2. delayed hits: hits of the phi superlayers close to the track (in x) in a time window around the muon t0.
#    A cluster = at least --min_cluster_hits hits within the max drift time; its time = time of its first hit.
#    dt = cluster time - muon t0. The muon's own hits give a peak at dt ~ 0 (within the drift time).
#    The drift time delays the cluster by 0 .. max drift time; for dt > max drift time this changes only the
#    normalization of the exponential, not its slope (see --fit_start).
#    --electron_time fit: instead of hit clusters, sl fits of the electron (phi superlayers, within the same x range,
#    cuts --electron_fit_cuts) are used; their t0 has no drift time delay, but an electron needs 4 hits in one
#    superlayer on a straight line, so the efficiency is lower.
# 3. fit of the dt histogram for fit_start < dt < fit_end: A exp(-dt/tau) + C, binned Poisson likelihood
#    C (accidental clusters, flat) is checked with the side band dt < --side_band_end, which has no decays.
#    Close before the muon (-10 us < dt < 0) there is an excess: some "stopping muons" are decay electrons themselves
#    (track in sl 3 + sl 2 only), and their muon came before. Therefore the side band ends well before dt = 0.
#
# Expectation: mu+ decay with tau = 2.197 us; mu- are captured in aluminium, tau = 0.864 us and only ~39 % decay
# with an electron. A single exponential gives an effective tau in between; --two_component fits the charge ratio
# r = N(mu+)/N(mu-) with both lifetimes fixed.
#
# Checks:
#   --candidates through_going / random: null tests, the same analysis with muons which left the chamber (sl 1 fit)
#       or with random times: no decays, the dt distribution must be flat (an exponential there = instrumental effect)
#   --isolation: no other through-going muon within +- this time (multi-muon events)
#   --electron_time cluster / fit: electron time from the first hit of a cluster or from an sl fit t0
#   --electron_sl top / bottom: clusters only in sl 3 (electron going up, through the cells of the muon) or sl 1
#   --time_fraction, --x_range, --tan_alpha_range: subsets of the candidates
#   --scan: runs a list of variations (fit range, binning, cuts, subsets, null tests) with the data loaded once,
#       and writes a table of tau for each (muon_lifetime_scan.csv in --store_plots)
#   always: time differences of consecutive through-going muons (multi-muon correlations would show up at small dt)
#################################################################

import argparse
import copy
import csv
import os
import sys
import numpy as np
from scipy.optimize import minimize

from analysis_tools.utils.root_utils import log
from analysis_tools.utils import plot_utils
plot_utils.setup_backend(show_plots="--show_plots" in sys.argv)
import matplotlib as mpl
import matplotlib.pyplot as plt

from analysis_tools.utils import data_utils, hist_utils, root_utils
from analysis_tools.utils import dt_chamber_utils
from analysis_tools.params import params

# ---------------------------------------------------------------

FIT_KEYS = ["sl", "t0", "x0", "tan_alpha", "wi3", "chi2/ndf"]
HIT_KEYS = ["ts", "sl", "ly", "wi"]

TAU_MU = 2.197           # us, free muon (mu+)
TAU_MU_MINUS_AL = 0.864  # us, mu- in aluminium (decay + nuclear capture)

US_PER_TU = plot_utils.TS_UNIT_NS * 1e-3

# -----------------------------------------
# geometry helpers
# -----------------------------------------

### position of the wire of every cell along the measured axis (h) and in z, as arrays indexed [sl, ly, wi]
# (nan for cells which do not exist); for the phi superlayers h = x, for the theta superlayer h = y
def wire_position_tables():
    h_table = np.full((4, 4, 64), np.nan)
    z_table = np.full((4, 4, 64), np.nan)
    for sl, ly, wi in dt_chamber_utils.chamber_cells():
        h, z = dt_chamber_utils.wire_position(sl, ly, wi)
        h_table[sl, ly, wi] = h
        z_table[sl, ly, wi] = z
    return h_table, z_table

### dead / masked cells as boolean array indexed [sl, ly, wi]
def dead_cell_table():
    dead = np.zeros((4, 4, 64), dtype=bool)
    for sl, ly, wi in dt_chamber_utils.excluded_cells():
        dead[sl, ly, wi] = True
    return dead

### track position (h) of sl fits at height z in the chamber frame; works with arrays
# an sl fit is h = x0 + (z - z_ref) * tan_alpha in its track frame, with the reference wire (sl, layer 3, wi3)
def fit_h_at_z(sl, wi3, x0, tan_alpha, z, h_table, z_table):
    h_ref = h_table[sl, 3, wi3]
    z_ref = z_table[sl, 3, wi3]
    return h_ref + x0 + (z - z_ref) * tan_alpha

### for every track position h in layer (sl, ly): the closest wire, and whether h is inside the layer (with a margin)
def closest_wires(sl, ly, h, h_table, margin):
    wire_list = np.array(dt_chamber_utils.wires(sl, ly))
    h_wires = h_table[sl, ly, wire_list]
    order = np.argsort(h_wires)
    wire_list, h_wires = wire_list[order], h_wires[order]
    half_cell = dt_chamber_utils.cell_width(sl) / 2
    inside = (h >= h_wires[0] - half_cell + margin) & (h <= h_wires[-1] + half_cell - margin)
    i = np.clip(np.searchsorted(h_wires, h), 1, len(h_wires) - 1)
    left_closer = np.abs(h - h_wires[i - 1]) < np.abs(h - h_wires[i])
    i = np.where(left_closer, i - 1, i)
    return wire_list[i], inside

### for every time t: is there a time in sorted_times within +- tolerance (and its index)
def has_match(sorted_times, t, tolerance):
    j = np.searchsorted(sorted_times, t - tolerance)
    j_safe = np.minimum(j, len(sorted_times) - 1)
    found = (j < len(sorted_times)) & (sorted_times[j_safe] < t + tolerance)
    return found, j_safe

### the sl fits of one muon (different lateralities, close in time): keep the one with the best chi2/ndf
def best_fit_per_muon(fits, t0_tolerance):
    order = np.argsort(fits["t0"])
    t0 = fits["t0"][order]
    chi2 = fits["chi2/ndf"][order]
    keep = []
    i = 0
    while i < len(t0):
        j = i
        while j + 1 < len(t0) and t0[j + 1] - t0[i] < t0_tolerance:
            j += 1
        best = i + np.argmin(chi2[i:j + 1])
        keep.append(order[best])
        i = j + 1
    selected = {}
    for key in fits:
        selected[key] = fits[key][np.array(keep, dtype=int)]
    return selected

### start times of the hit clusters (at least min_hits hits within window) in sorted hit times
def cluster_times(times, min_hits, window):
    starts = []
    i = 0
    while i < len(times):
        j = np.searchsorted(times, times[i] + window, side="right")
        if j - i >= min_hits:
            starts.append(times[i])
            i = j
        else:
            i += 1
    return starts

### hit clusters in sorted hit times: at least min_hits hits in at least min_cells different cells within window
# returns a list of (start time, indices of the hits of the cluster)
def hit_clusters(times, cells, min_hits, min_cells, window):
    clusters = []
    i = 0
    while i < len(times):
        j = np.searchsorted(times, times[i] + window, side="right")
        if j - i >= min_hits and len(np.unique(cells[i:j])) >= min_cells:
            clusters.append((times[i], np.arange(i, j)))
            i = j
        else:
            i += 1
    return clusters

### electron window ("cone"): where an electron from the stopping muon can be seen
# The muon stopped somewhere on its track inside the gap between the superlayers (z_gap); where exactly is unknown.
# An electron starting at a point (x_s, z_s) of that track segment and going straight with |tan(angle to vertical)| <= tan_max
# reaches height z at most tan_max * |z - z_s| away from x_s. A hit is inside the window if this holds for at least one
# point of the segment, with half a cell (the drift distance is not used) as extra margin.
# No fit and no extrapolation of the electron are involved: the window is given only by the muon track and tan_max.
CONE_N_POINTS = 41  # points along the muon track segment in the gap

def in_electron_window(h, z, muon_line, z_gap, tan_max, margin):
    z_s = np.linspace(z_gap[0], z_gap[1], CONE_N_POINTS)
    x_s = muon_line[0] + muon_line[1] * z_s
    reach = tan_max * np.abs(np.asarray(z)[:, None] - z_s[None, :]) + margin
    return np.any(np.abs(np.asarray(h)[:, None] - x_s[None, :]) <= reach, axis=1)

### outline of the electron window at heights z (for the event display)
def electron_window_limits(z, muon_line, z_gap, tan_max, margin):
    z_s = np.linspace(z_gap[0], z_gap[1], CONE_N_POINTS)
    x_s = muon_line[0] + muon_line[1] * z_s
    reach = tan_max * np.abs(z[:, None] - z_s[None, :]) + margin
    return np.amin(x_s[None, :] - reach, axis=1), np.amax(x_s[None, :] + reach, axis=1)

### topology checks of an electron candidate (hits h, z in superlayers sls)
# reject_both_sl: hits in both phi superlayers = a particle crossing the chamber (another muon), not an electron
#                 starting between them
# cone_tan > 0: every hit must be inside the electron window of the muon (see in_electron_window)
def check_electron(muon_line, z_gap, sls, h, z, cfg):
    if cfg["reject_both_sl"] and len(np.unique(sls)) > 1:
        return False
    if cfg["cone_tan"] > 0:
        margin = dt_chamber_utils.cell_width(dt_chamber_utils.phi_superlayers()[0]) / 2
        if not np.all(in_electron_window(h, z, muon_line, z_gap, cfg["cone_tan"], margin)):
            return False
    return True

# -----------------------------------------
# fit
# -----------------------------------------

### fit functions (t in us)
def single_exponential(t, A, tau, C):
    return A * np.exp(-t / tau) + C

def two_lifetimes(t, A, r, C):
    # decay electrons of mu+ (fraction r/(1+r)) and of mu- in aluminium (fraction 1/(1+r), only tau_-/tau_mu decay)
    mu_plus = r / (1 + r) * np.exp(-t / TAU_MU) / TAU_MU
    mu_minus = 1 / (1 + r) * (TAU_MU_MINUS_AL / TAU_MU) * np.exp(-t / TAU_MU_MINUS_AL) / TAU_MU_MINUS_AL
    return A * (mu_plus + mu_minus) + C

### binned Poisson likelihood fit: returns parameters, their errors, and the deviance (chi2-like goodness of fit)
def poisson_fit(model, t, counts, p0, bounds):
    # -ln L up to a constant, written as half the deviance: it is ~ ndf/2 at the minimum (not a huge number),
    # so that the minimizer does not stop early because of the relative precision of a large -ln L
    def nll(p):
        with np.errstate(over="ignore", invalid="ignore"):
            mu = model(t, *p)
        if not np.all(np.isfinite(mu)) or np.any(mu <= 0):
            return 1e30
        with np.errstate(divide="ignore", invalid="ignore"):
            log_term = np.where(counts > 0, counts * np.log(counts / mu), 0.0)
        return np.sum(mu - counts + log_term)
    # robust search first (Nelder-Mead), then refine within the bounds
    start = minimize(nll, p0, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-10})
    x_start = start.x
    for i in range(len(x_start)):
        low, high = bounds[i]
        if low is not None:
            x_start[i] = max(x_start[i], low)
        if high is not None:
            x_start[i] = min(x_start[i], high)
    # refine from there and from the start values, keep the better one (protects against a bad Nelder-Mead result,
    # e.g. when there is no signal and A, tau are not constrained)
    popt = None
    for x_init in [x_start, np.array(p0, dtype=float)]:
        result = minimize(nll, x_init, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 10000})
        if popt is None or nll(result.x) < nll(popt):
            popt = result.x
    # errors from the curvature of -ln L (finite differences), cov = H^-1
    n = len(popt)
    hessian = np.zeros((n, n))
    steps = 1e-4 * np.maximum(np.abs(popt), 1e-2)
    for i in range(n):
        for j in range(n):
            p_pp = popt.copy(); p_pp[i] += steps[i]; p_pp[j] += steps[j]
            p_pm = popt.copy(); p_pm[i] += steps[i]; p_pm[j] -= steps[j]
            p_mp = popt.copy(); p_mp[i] -= steps[i]; p_mp[j] += steps[j]
            p_mm = popt.copy(); p_mm[i] -= steps[i]; p_mm[j] -= steps[j]
            hessian[i, j] = (nll(p_pp) - nll(p_pm) - nll(p_mp) + nll(p_mm)) / (4 * steps[i] * steps[j])
    # (pinv: no crash if a parameter is not constrained, e.g. no signal in a null test; its error is then meaningless)
    with np.errstate(invalid="ignore"):
        perr = np.sqrt(np.diag(np.linalg.pinv(hessian)))
    deviance = 2 * nll(popt)
    return popt, perr, deviance

# -----------------------------------------
# analysis steps
# -----------------------------------------

### read sl fits and dt hits, prepare everything that does not depend on the analysis settings
def load_data(args):
    data = {}
    data["top_sl"] = dt_chamber_utils.TOP_PHI_SUPERLAYER
    data["bottom_sl"] = [sl for sl in dt_chamber_utils.phi_superlayers() if sl != data["top_sl"]][0]
    data["theta_sl"] = dt_chamber_utils.theta_superlayer()
    data["h_table"], data["z_table"] = wire_position_tables()
    data["dead"] = dead_cell_table()

    ### sl fits
    cuts = data_utils.parse_cuts(args.cuts)
    electron_cuts = data_utils.parse_cuts(args.electron_fit_cuts)
    keys = list(FIT_KEYS)
    for cut in cuts + electron_cuts:
        if cut[0] not in keys:
            keys.append(cut[0])
    log(f"###### Importing sl fits from {args.sl_fits_file}...")
    all_fits = root_utils.read_tree(args.sl_fits_file, root_utils.DEFAULT_TREE, branches=keys)
    n_all = root_utils.length(all_fits)
    all_fits["row"] = np.arange(n_all)  # row in the file: the hits of an electron fit are read from there for the event display
    data["sl_fits_file"] = args.sl_fits_file
    fits = all_fits
    if len(cuts) > 0:
        fits = data_utils.cut_data(all_fits, cuts, silent=True)
        log(f"muon fit cuts {cuts}: {root_utils.length(fits):,} / {n_all:,} sl fits selected")

    ### electron fits (phi superlayers, own cuts): t0 and track position in the middle of their superlayer
    electron_fits = all_fits
    if len(electron_cuts) > 0:
        electron_fits = data_utils.cut_data(all_fits, electron_cuts, silent=True)
    log(f"electron fit cuts {electron_cuts}: {root_utils.length(electron_fits):,} / {n_all:,} sl fits selected")
    del all_fits
    data["electron_fits"] = {}
    for sl in dt_chamber_utils.phi_superlayers():
        selected = {}
        for key in FIT_KEYS + ["row"]:
            selected[key] = electron_fits[key][electron_fits["sl"] == sl]
        selected = best_fit_per_muon(selected, params._muon_tgroup_tolerance)
        order = np.argsort(selected["t0"])
        z_mid = np.mean([dt_chamber_utils.layer_z(sl, ly) for ly in dt_chamber_utils.layers(sl)])
        data["electron_fits"][sl] = {
            "t0": selected["t0"][order],
            "wi3": selected["wi3"][order],
            "x0": selected["x0"][order],
            "tan_alpha": selected["tan_alpha"][order],
            "row": selected["row"][order],
            "x_mid": fit_h_at_z(sl, selected["wi3"][order], selected["x0"][order], selected["tan_alpha"][order], z_mid,
                                data["h_table"], data["z_table"]),
        }
    del electron_fits

    for name, sl in [("top", data["top_sl"]), ("bottom", data["bottom_sl"]), ("theta", data["theta_sl"])]:
        selected = {}
        for key in FIT_KEYS:
            selected[key] = fits[key][fits["sl"] == sl]
        selected = best_fit_per_muon(selected, params._muon_tgroup_tolerance)
        order = np.argsort(selected["t0"])
        for key in selected:
            selected[key] = selected[key][order]
        data[name] = selected
    log(f"muons with a fit in the top superlayer (sl {data['top_sl']}): {len(data['top']['t0']):,}")

    # through-going muons anywhere in the chamber (top and bottom fit at the same time), for multi-muon checks
    found, _ = has_match(data["bottom"]["t0"], data["top"]["t0"], params._muon_tgroup_tolerance)
    data["through_t0_all"] = data["top"]["t0"][found]
    log(f"through-going muons (sl {data['top_sl']} and sl {data['bottom_sl']} fit): {len(data['through_t0_all']):,}")

    ### dt hits (sorted in time)
    log(f"###### Importing dt hits from {args.dt_hits_file}...")
    hits = root_utils.read_tree(args.dt_hits_file, root_utils.DT_HITS_TREE, branches=HIT_KEYS)
    order = np.argsort(hits["ts"], kind="stable")
    for key in hits:
        hits[key] = hits[key][order]
    hits["h"] = data["h_table"][hits["sl"], hits["ly"], hits["wi"]]
    hits["z"] = data["z_table"][hits["sl"], hits["ly"], hits["wi"]]
    data["hits"] = hits
    data["t_start"], data["t_end"] = hits["ts"][0], hits["ts"][-1]
    data["duration"] = plot_utils.TS_UNIT_NS * 1e-9 * float(data["t_end"] - data["t_start"])
    log(f"dt hits: {len(hits['ts']):,}, measurement duration = {data['duration']:.1f} s")
    return data

### stopping muon candidates and through-going muons (both inside the acceptance), depends on the selection settings
def select_muons(data, cfg):
    top, bottom_sl, theta_sl = data["top"], data["bottom_sl"], data["theta_sl"]
    h_table, z_table = data["h_table"], data["z_table"]
    tolerance = params._muon_tgroup_tolerance
    n_top = len(top["t0"])
    counts = {}

    ### acceptance in x: every bottom layer crossed inside the layer, through live cells
    accepted = np.ones(n_top, dtype=bool)
    for ly in dt_chamber_utils.layers(bottom_sl):
        x_ly = fit_h_at_z(data["top_sl"], top["wi3"], top["x0"], top["tan_alpha"], dt_chamber_utils.layer_z(bottom_sl, ly), h_table, z_table)
        wires, inside = closest_wires(bottom_sl, ly, x_ly, h_table, cfg["acceptance_margin"])
        accepted &= inside & ~data["dead"][bottom_sl, ly, wires]
    counts["outside_x"] = int(np.sum(~accepted))

    ### acceptance in y: theta fit at the same time, track inside the wire length at the bottom superlayer
    if not cfg["no_theta"]:
        found, j = has_match(data["theta"]["t0"], top["t0"], tolerance)
        counts["no_theta"] = int(np.sum(accepted & ~found))
        first_wire = dt_chamber_utils.wires(bottom_sl, 0)[0]
        y_low = dt_chamber_utils.cell(bottom_sl, 0, first_wire)["low"][dt_chamber_utils.Y] + cfg["acceptance_margin"]
        y_high = dt_chamber_utils.cell(bottom_sl, 0, first_wire)["high"][dt_chamber_utils.Y] - cfg["acceptance_margin"]
        inside_y = np.ones(n_top, dtype=bool)
        theta = data["theta"]
        for ly in dt_chamber_utils.layers(bottom_sl):
            y = fit_h_at_z(theta_sl, theta["wi3"][j], theta["x0"][j], theta["tan_alpha"][j], dt_chamber_utils.layer_z(bottom_sl, ly), h_table, z_table)
            inside_y &= (y >= y_low) & (y <= y_high)
        counts["outside_y"] = int(np.sum(accepted & found & ~inside_y))
        accepted &= found & inside_y

    ### bottom superlayer fit at the same time: through-going muon
    bottom_fit, _ = has_match(data["bottom"]["t0"], top["t0"], tolerance)
    through_going = accepted & bottom_fit

    ### bottom hits close to the track within the drift time (vectorized: all (muon, hit) pairs in the time window)
    hits = data["hits"]
    is_bottom = hits["sl"] == bottom_sl
    b_ts, b_h, b_z = hits["ts"][is_bottom], hits["h"][is_bottom], hits["z"][is_bottom]
    check = np.where(accepted & ~bottom_fit)[0]
    i0 = np.searchsorted(b_ts, top["t0"][check] - tolerance)
    i1 = np.searchsorted(b_ts, top["t0"][check] + params._dt_max_drift_time + tolerance)
    n_pairs = i1 - i0
    muon_of_pair = np.repeat(np.arange(len(check)), n_pairs)
    hit_of_pair = np.repeat(i0, n_pairs) + (np.arange(np.sum(n_pairs)) - np.repeat(np.cumsum(n_pairs) - n_pairs, n_pairs))
    m = check[muon_of_pair]
    x_track = fit_h_at_z(data["top_sl"], top["wi3"][m], top["x0"][m], top["tan_alpha"][m], b_z[hit_of_pair], h_table, z_table)
    close = np.abs(b_h[hit_of_pair] - x_track) < cfg["veto_width"]
    vetoed = np.zeros(n_top, dtype=bool)
    vetoed[check[np.unique(muon_of_pair[close])]] = True
    stopping = accepted & ~bottom_fit & ~vetoed

    counts["accepted"] = int(np.sum(accepted))
    counts["bottom_fit"] = int(np.sum(through_going))
    counts["bottom_hits"] = int(np.sum(accepted & ~bottom_fit & vetoed))
    counts["stopping"] = int(np.sum(stopping))
    return np.where(stopping)[0], np.where(through_going)[0], counts

### the muons to analyze for one configuration: stopping candidates, or for the null tests through-going muons / random times
def candidate_muons(data, selection, cfg, rng):
    stop_idx, through_idx, _ = selection
    top = data["top"]
    if cfg["candidates"] == "through_going":
        idx = through_idx
        if len(idx) > cfg["n_null"]:
            idx = np.sort(rng.choice(idx, size=cfg["n_null"], replace=False))
    else:
        idx = stop_idx
    muons = {}
    for key in ["t0", "x0", "tan_alpha", "wi3"]:
        muons[key] = top[key][idx].copy()
    if cfg["candidates"] == "random":
        # geometry of the stopping candidates, but random times: no correlated hits at all
        window = cfg["dt_window"] / US_PER_TU
        muons["t0"] = rng.uniform(data["t_start"] + window, data["t_end"] - window, size=len(idx))

    ### subsets
    z_gap_top = dt_chamber_utils.layer_z(data["top_sl"], 0)
    x_gap = fit_h_at_z(data["top_sl"], muons["wi3"], muons["x0"], muons["tan_alpha"], z_gap_top, data["h_table"], data["z_table"])
    t_frac = (muons["t0"] - data["t_start"]) / (data["t_end"] - data["t_start"])
    keep = (t_frac >= cfg["time_fraction"][0]) & (t_frac < cfg["time_fraction"][1])
    keep &= (x_gap >= cfg["x_range"][0]) & (x_gap < cfg["x_range"][1])
    keep &= (np.abs(muons["tan_alpha"]) >= cfg["tan_alpha_range"][0]) & (np.abs(muons["tan_alpha"]) < cfg["tan_alpha_range"][1])
    if cfg["isolation"] > 0:
        # no other through-going muon within +- isolation (the muon itself excluded)
        through = data["through_t0_all"]
        iso = cfg["isolation"] / US_PER_TU
        n_near = np.searchsorted(through, muons["t0"] + iso) - np.searchsorted(through, muons["t0"] - iso)
        n_self = np.searchsorted(through, muons["t0"] + params._muon_tgroup_tolerance) - np.searchsorted(through, muons["t0"] - params._muon_tgroup_tolerance)
        keep &= (n_near - n_self) == 0
    for key in muons:
        muons[key] = muons[key][keep]
    return muons

### delayed hit clusters around the muons: dt in us, and a few candidates for event displays
def find_clusters(data, muons, cfg):
    hits = data["hits"]
    electron_sls = {"both": dt_chamber_utils.phi_superlayers(), "top": [data["top_sl"]], "bottom": [data["bottom_sl"]]}[cfg["electron_sl"]]
    use = np.where(np.isin(hits["sl"], electron_sls))[0]
    ts, h = hits["ts"][use], hits["h"][use]
    cell_id = hits["sl"][use].astype(np.int64) * 10000 + hits["ly"][use].astype(np.int64) * 100 + hits["wi"][use]
    z_gap = np.array([max(dt_chamber_utils.layer_z(data["bottom_sl"], ly) for ly in dt_chamber_utils.layers(data["bottom_sl"])),
                      dt_chamber_utils.layer_z(data["top_sl"], 0)])  # the muon stops between these heights
    window = cfg["dt_window"] / US_PER_TU
    dt_clusters = []
    displays = []
    for i in range(len(muons["t0"])):
        t0 = muons["t0"][i]
        x_gap = fit_h_at_z(data["top_sl"], muons["wi3"][i], muons["x0"][i], muons["tan_alpha"][i], z_gap, data["h_table"], data["z_table"])
        x_low, x_high = np.amin(x_gap) - cfg["search_radius"], np.amax(x_gap) + cfg["search_radius"]
        muon_line = (fit_h_at_z(data["top_sl"], muons["wi3"][i], muons["x0"][i], muons["tan_alpha"][i], 0.0, data["h_table"], data["z_table"]),
                     muons["tan_alpha"][i])
        i0 = np.searchsorted(ts, t0 - window)
        i1 = np.searchsorted(ts, t0 + window)
        near = (h[i0:i1] >= x_low) & (h[i0:i1] <= x_high)
        near_idx = use[i0:i1][near]  # indices into data["hits"]
        # electrons: list of (time, hit indices of the cluster or None, electron fit or None)
        electrons = []
        if cfg["electron_time"] == "cluster":
            for t, members in hit_clusters(ts[i0:i1][near], cell_id[i0:i1][near], cfg["min_cluster_hits"],
                                           cfg["min_cluster_cells"], params._dt_max_drift_time):
                cluster_hits = near_idx[members]
                if check_electron(muon_line, z_gap, hits["sl"][cluster_hits], hits["h"][cluster_hits], hits["z"][cluster_hits], cfg):
                    electrons.append((t, cluster_hits, None))
        else:
            # t0 of the sl fits in the electron superlayers, whose track is in the same x range
            fit_list = []
            for sl in electron_sls:
                ef = data["electron_fits"][sl]
                j0 = np.searchsorted(ef["t0"], t0 - window)
                j1 = np.searchsorted(ef["t0"], t0 + window)
                for j in range(j0, j1):
                    if x_low <= ef["x_mid"][j] <= x_high:
                        fit_list.append((ef["t0"][j], sl, j))
            # one electron often gives several sl fits (other hit combinations / lateralities, t0 a few 10 ns apart,
            # or one fit per superlayer): fits within the max drift time count as one electron, at the earliest t0.
            # Without this, entries come in correlated pairs and the histogram fluctuates more than Poisson.
            fit_list.sort()
            k = 0
            while k < len(fit_list):
                t_first, sl, j = fit_list[k]
                ef = data["electron_fits"][sl]
                electron_fit = {"sl": sl, "t0": t_first, "wi3": ef["wi3"][j], "x0": ef["x0"][j], "tan_alpha": ef["tan_alpha"][j],
                                "row": ef["row"][j]}
                # same checks as for clusters, with the fitted track at the wires of its 4 layers in place of the hits
                z_fit = np.array([dt_chamber_utils.layer_z(sl, ly) for ly in dt_chamber_utils.layers(sl)])
                h_fit = fit_h_at_z(sl, ef["wi3"][j], ef["x0"][j], ef["tan_alpha"][j], z_fit, data["h_table"], data["z_table"])
                if check_electron(muon_line, z_gap, np.full(len(z_fit), sl), h_fit, z_fit, cfg):
                    electrons.append((t_first, None, electron_fit))
                while k < len(fit_list) and fit_list[k][0] - t_first <= params._dt_max_drift_time:
                    k += 1
        for t, electron_hits, electron_fit in electrons:
            dt_us = (t - t0) * US_PER_TU
            dt_clusters.append(dt_us)
            if cfg["fit_start"] <= dt_us <= 10 and len(displays) < cfg["n_displays"]:
                displays.append({"muon": {key: muons[key][i] for key in muons}, "dt_us": dt_us, "x_range": (x_low, x_high),
                                 "electron_hits": electron_hits, "electron_fit": electron_fit,
                                 "z_gap": z_gap, "muon_line": muon_line})
    return np.array(dt_clusters), displays

### dt histogram, side band and fits; returns a dict with all numbers
def fit_dt(dt_clusters, n_muons, cfg):
    res = {"n_muons": n_muons, "n_clusters": len(dt_clusters)}
    edges = np.arange(-cfg["dt_window"], cfg["dt_window"] + cfg["bin_width"] / 2, cfg["bin_width"])
    counts, _ = np.histogram(dt_clusters, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2
    res["edges"], res["counts"], res["centers"] = edges, counts, centers
    side_band = centers < cfg["side_band_end"]
    res["C_side"] = np.mean(counts[side_band])
    res["err_C_side"] = np.sqrt(np.sum(counts[side_band])) / np.sum(side_band)
    in_fit = (centers > cfg["fit_start"]) & (centers < cfg["fit_end"])
    n_fit = np.sum(counts[in_fit])
    # excess over the side band in the fit range (= decays seen there; must be ~0 in the null tests)
    res["excess"] = n_fit - res["C_side"] * np.sum(in_fit)
    res["err_excess"] = np.sqrt(n_fit + (np.sum(in_fit) * res["err_C_side"])**2)
    res["fit_ok"] = n_fit > 20
    if not res["fit_ok"]:
        return res
    t_fit, y_fit = centers[in_fit], counts[in_fit]
    res["ndf"] = len(t_fit) - (2 if cfg["fix_C"] else 3)
    C0 = max(res["C_side"], 0.1)
    if cfg["fix_C"]:
        model = lambda t, A, tau: single_exponential(t, A, tau, res["C_side"])
        popt, perr, deviance = poisson_fit(model, t_fit, y_fit, [max(y_fit[0] - C0, 1), 2.0], bounds=[(0, None), (0.05, 20)])
        popt, perr = np.append(popt, res["C_side"]), np.append(perr, 0.0)
    else:
        popt, perr, deviance = poisson_fit(single_exponential, t_fit, y_fit, [max(y_fit[0] - C0, 1), 2.0, C0],
                                           bounds=[(0, None), (0.05, 20), (1e-6, None)])
    res["popt"], res["perr"], res["deviance"] = popt, perr, deviance
    res["tau"], res["err_tau"], res["C"], res["err_C"] = popt[1], perr[1], popt[2], perr[2]
    if cfg["two_component"]:
        popt2, perr2, deviance2 = poisson_fit(two_lifetimes, t_fit, y_fit, [max(res["excess"], 1) * cfg["bin_width"], 1.25, C0],
                                              bounds=[(0, None), (0.01, 100), (1e-6, None)])
        res["popt2"], res["perr2"], res["deviance2"] = popt2, perr2, deviance2
    return res

### run one configuration: candidates -> clusters -> fit
def run_config(data, selections, cfg, rng):
    key = (cfg["acceptance_margin"], cfg["veto_width"], cfg["no_theta"])
    if key not in selections:
        log(f"selection with acceptance margin {key[0]:g} mm, veto width {key[1]:g} mm, no_theta = {key[2]}...")
        selections[key] = select_muons(data, cfg)
    muons = candidate_muons(data, selections[key], cfg, rng)
    dt_clusters, displays = find_clusters(data, muons, cfg)
    res = fit_dt(dt_clusters, len(muons["t0"]), cfg)
    return res, displays, selections[key][2]

# -----------------------------------------
# output
# -----------------------------------------

def log_result(res, cfg, name):
    log(f"--- {name}: {res['n_muons']:,} muons, {res['n_clusters']:,} electron candidates ({cfg['electron_time']}) within +-{cfg['dt_window']:g} us")
    log(f"  side band dt < {cfg['side_band_end']:g} us: {res['C_side']:.3f} +- {res['err_C_side']:.3f} entries per bin")
    frac = 100 * res["excess"] / max(res["n_muons"], 1)
    log(f"  excess over the side band for {cfg['fit_start']:g} < dt < {cfg['fit_end']:g} us: {res['excess']:.1f} +- {res['err_excess']:.1f} "
        f"({frac:.2f} % of the muons)")
    if not res["fit_ok"]:
        log("  too few clusters for a fit")
        return
    c_text = "fixed to side band" if cfg["fix_C"] else f"{res['C']:.3f} +- {res['err_C']:.3f}"
    log(f"  Poisson fit A exp(-t/tau) + C: tau = {res['tau']:.3f} +- {res['err_tau']:.3f} us, C = {c_text}, "
        f"deviance/ndf = {res['deviance']:.1f}/{res['ndf']}")
    if "popt2" in res:
        log(f"  mu+ (tau = {TAU_MU} us) + mu- in Al (tau = {TAU_MU_MINUS_AL} us) + C: r = N(mu+)/N(mu-) = "
            f"{res['popt2'][1]:.2f} +- {res['perr2'][1]:.2f}, C = {res['popt2'][2]:.3f} +- {res['perr2'][2]:.3f}, "
            f"deviance/ndf = {res['deviance2']:.1f}/{len(res['centers'][(res['centers'] > cfg['fit_start']) & (res['centers'] < cfg['fit_end'])]) - 3}")

def plot_dt(res, cfg, title, name, args):
    centers, counts = res["centers"], res["counts"]
    for log_scale in [False, True]:
        fig, ax = plt.subplots(1, 1, figsize=(11, 6))
        label = "hit clusters" if cfg["electron_time"] == "cluster" else "electron sl fits"
        ax.errorbar(centers, counts, yerr=np.sqrt(counts), linestyle="", marker=".", color="black", label=label)
        ax.hlines(res["C_side"], centers[0], cfg["side_band_end"], color="tab:gray", linestyle="--",
                  label=f"side band $\\Delta t < {cfg['side_band_end']:g}\\,\\mu$s")
        ax.axvspan(-cfg["fit_start"], cfg["fit_start"], color="tab:gray", alpha=0.15, label="muon hits, not fitted")
        if res["fit_ok"]:
            t_line = np.linspace(cfg["fit_start"], cfg["fit_end"], 300)
            ax.plot(t_line, single_exponential(t_line, *res["popt"]), color="tab:red",
                    label=f"$A\\,e^{{-t/\\tau}} + C$, $\\tau = {res['tau']:.2f} \\pm {res['err_tau']:.2f}\\,\\mu$s")
            if "popt2" in res:
                ax.plot(t_line, two_lifetimes(t_line, *res["popt2"]), color="tab:blue", linestyle="--",
                        label=f"$\\mu^+$ + $\\mu^-$(Al), $r = {res['popt2'][1]:.2f} \\pm {res['perr2'][1]:.2f}$")
        ax.set_xlabel(r"$\Delta t$ = electron time $-$ muon $t_0$ [$\mu$s]")
        ax.set_ylabel(f"entries / {cfg['bin_width']:g} $\\mu$s")
        ax.set_title(title, fontsize=14)
        if log_scale:
            ax.set_yscale("log")
            ax.set_ylim(bottom=0.5)
        ax.legend(prop={"size": 12})
        hist_utils.add_infobox(ax=ax, info_str=f"muons: {res['n_muons']:,}\nelectron candidates: {res['n_clusters']:,}", info_loc="bottom left")
        fig.tight_layout()
        plot_utils.save_figure(fig, name + ("_log" if log_scale else ""), args)

### event display (x-z) of a candidate: all phi superlayer hits around it, colored by their time after the muon
# squares: hits of the muon itself (within its drift time), stars: hits of the electron cluster (cluster mode),
# dashed line: electron sl fit (fit mode), gray band: x range searched for the electron
def plot_candidate(data, display, cfg, name, args):
    hits = data["hits"]
    muon, dt_e = display["muon"], display["dt_us"]
    t0 = muon["t0"]
    z_line = np.linspace(*dt_chamber_utils.superlayers_range(dt_chamber_utils.Z), 50)
    x_line = fit_h_at_z(data["top_sl"], muon["wi3"], muon["x0"], muon["tan_alpha"], z_line, data["h_table"], data["z_table"])
    x_center = np.mean(x_line)
    t_max_us = max(10.0, dt_e + 1.0)

    # all phi superlayer hits in the displayed area, from 1 us before the muon to t_max_us after it
    i0 = np.searchsorted(hits["ts"], t0 - 1.0 / US_PER_TU)
    i1 = np.searchsorted(hits["ts"], t0 + t_max_us / US_PER_TU)
    idx = np.arange(i0, i1)
    shown = np.isin(hits["sl"][idx], dt_chamber_utils.phi_superlayers()) & (np.abs(hits["h"][idx] - x_center) < 400)
    idx = idx[shown]
    dt_us = (hits["ts"][idx] - t0) * US_PER_TU
    muon_window = (hits["ts"][idx] >= t0 - params._muon_tgroup_tolerance) & (hits["ts"][idx] <= t0 + params._dt_max_drift_time + params._muon_tgroup_tolerance)
    is_electron = np.zeros(len(idx), dtype=bool)
    if display["electron_hits"] is not None:
        is_electron = np.isin(idx, display["electron_hits"])
    if display["electron_fit"] is not None:
        # the hits of the electron sl fit: wire wi<k> and time ts<k> of layer k, read from its row in the sl fits file
        ef = display["electron_fit"]
        hit_keys = [f"ts{k}" for k in range(4)] + [f"wi{k}" for k in range(4)]
        fit_row = root_utils.read_tree(data["sl_fits_file"], root_utils.DEFAULT_TREE, start=int(ef["row"]), stop=int(ef["row"]) + 1, branches=hit_keys)
        for k in range(4):
            ts_k = fit_row[f"ts{k}"][0]
            if not np.isfinite(ts_k):
                continue  # layer without hit (3 hit pattern)
            is_electron |= ((hits["sl"][idx] == ef["sl"]) & (hits["ly"][idx] == k) & (hits["wi"][idx] == fit_row[f"wi{k}"][0])
                            & (np.abs(hits["ts"][idx] - ts_k) <= 2))
    other = ~muon_window & ~is_electron

    fig, ax = plt.subplots(1, 1, figsize=(14, 7))
    plot_utils.draw_chamber(ax, "phi", wires=False, transparent=True)
    ax.axvspan(display["x_range"][0], display["x_range"][1], color="tab:gray", alpha=0.12, label="electron search range")
    style = {"cmap": "viridis", "vmin": -1, "vmax": t_max_us, "zorder": 3}
    sc = ax.scatter(hits["h"][idx][other], hits["z"][idx][other], c=dt_us[other], s=50, marker="o", edgecolor="black", label="other hits", **style)
    ax.scatter(hits["h"][idx][muon_window], hits["z"][idx][muon_window], c=dt_us[muon_window], s=90, marker="s", edgecolor="tab:red",
               linewidth=2, label="hits of the muon (within its drift time)", **style)
    if display["electron_fit"] is not None:
        electron_label = "hits of the electron sl fit"
    else:
        electron_label = f"electron cluster ($\\Delta t$ = {dt_e:.2f} $\\mu$s)"
    if np.any(is_electron):
        ax.scatter(hits["h"][idx][is_electron], hits["z"][idx][is_electron], c=dt_us[is_electron], s=260, marker="*", edgecolor="tab:orange",
                   linewidth=1.5, label=electron_label, **style)
    ax.plot(x_line, z_line, color="tab:red", label="muon track (sl 3 fit)")
    if display["electron_fit"] is not None:
        ef = display["electron_fit"]
        layer_z = [dt_chamber_utils.layer_z(ef["sl"], ly) for ly in dt_chamber_utils.layers(ef["sl"])]
        z_e = np.linspace(min(layer_z) - 20, max(layer_z) + 20, 20)
        x_e = fit_h_at_z(ef["sl"], ef["wi3"], ef["x0"], ef["tan_alpha"], z_e, data["h_table"], data["z_table"])
        ax.plot(x_e, z_e, color="tab:orange", linestyle="--", linewidth=2.5,
                label=f"electron sl {ef['sl']} fit ($\\Delta t$ = {dt_e:.2f} $\\mu$s)")
    if cfg["cone_tan"] > 0:
        # outline of the electron window above and below the gap
        margin = dt_chamber_utils.cell_width(dt_chamber_utils.phi_superlayers()[0]) / 2
        z_range = dt_chamber_utils.superlayers_range(dt_chamber_utils.Z)
        for z_part, label in [(np.linspace(display["z_gap"][1], z_range[1] + 15, 30), f"electron window ($|\\tan| \\leq$ {cfg['cone_tan']:g})"),
                              (np.linspace(z_range[0] - 15, display["z_gap"][0], 30), None)]:
            x_lo, x_hi = electron_window_limits(z_part, display["muon_line"], display["z_gap"], cfg["cone_tan"], margin)
            ax.fill_betweenx(z_part, x_lo, x_hi, color="tab:orange", alpha=0.12, label=label)
    ax.axhspan(display["z_gap"][0], display["z_gap"][1], color="tab:red", alpha=0.05, label="gap where the muon stopped")
    ax.set_xlim(x_center - 400, x_center + 400)
    ax.set_ylim(dt_chamber_utils.superlayers_range(dt_chamber_utils.Z)[0] - 15, dt_chamber_utils.superlayers_range(dt_chamber_utils.Z)[1] + 15)
    ax.set_xlabel("$x$ [mm]")
    ax.set_ylabel("$z$ [mm]")
    ax.set_title(f"Stopping muon candidate, $t_0$ = {t0:.0f} TU")
    ax.legend(prop={"size": 10}, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3, fancybox=False)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(r"hit time $-$ muon $t_0$ [$\mu$s]")
    fig.tight_layout()
    plot_utils.save_figure(fig, name, args)

### time differences of consecutive through-going muons: flat on the us scale for independent muons
def plot_muon_pairs(data, args):
    diff_us = np.diff(data["through_t0_all"]) * US_PER_TU
    edges = np.arange(0, 100.5, 1.0)
    counts, _ = np.histogram(diff_us, bins=edges)
    rate = len(data["through_t0_all"]) / data["duration"]
    log(f"consecutive through-going muons: rate {rate:.1f} Hz, pairs closer than 100 us: {np.sum(counts):,}")
    log(f"  mean per 1 us bin: 1-10 us: {np.mean(counts[1:10]):.2f}, 50-100 us: {np.mean(counts[50:]):.2f} "
        f"(flat for independent muons; an excess at small dt = correlated muons)")
    fig, ax = plt.subplots(1, 1, figsize=(11, 6))
    centers = (edges[:-1] + edges[1:]) / 2
    ax.errorbar(centers, counts, yerr=np.sqrt(counts), linestyle="", marker=".", color="black")
    ax.set_xlabel(r"time to the next through-going muon [$\mu$s]")
    ax.set_ylabel(r"pairs / 1 $\mu$s")
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    plot_utils.save_figure(fig, "muon_lifetime_muon_pairs", args)

# variations which select a subset of the nominal muons: for these the "shift" column is meaningful
MUON_SUBSET_VARIATIONS = ["veto width 105 mm", "acceptance margin 84 mm", "first half of the run", "second half of the run",
                          "x < 1050 mm", "x >= 1050 mm", "|tan alpha| < 0.3", "|tan alpha| >= 0.3", "isolation 20 us"]

### list of variations for --scan: (name, changes of the configuration)
def scan_variations(nominal):
    half = (nominal["x_range"][0] + nominal["x_range"][1]) / 2 if np.isfinite(nominal["x_range"][1]) else 1050
    return [
        ("nominal", {}),
        ("bin width 0.1 us", {"bin_width": 0.1}),
        ("bin width 0.5 us", {"bin_width": 0.5}),
        ("fit start 0.6 us", {"fit_start": 0.6}),
        ("fit start 1.5 us", {"fit_start": 1.5}),
        ("fit start 2 us", {"fit_start": 2.0}),
        ("fit start 3 us", {"fit_start": 3.0}),
        ("fit end 10 us", {"fit_end": 10.0}),
        ("fit end 15 us", {"fit_end": 15.0}),
        ("C fixed to side band", {"fix_C": True}),
        ("search radius 75 mm", {"search_radius": 75.0}),
        ("search radius 300 mm", {"search_radius": 300.0}),
        ("min cluster hits 3", {"min_cluster_hits": 3}),
        ("min cluster hits 4", {"min_cluster_hits": 4}),
        ("min 2 different cells", {"min_cluster_cells": 2}),
        ("reject hits in sl 1 and sl 3", {"reject_both_sl": True}),
        ("electron window tan 2", {"cone_tan": 2.0}),
        ("electron window tan 1", {"cone_tan": 1.0}),
        ("all topology cuts (tan 2)", {"min_cluster_cells": 2, "reject_both_sl": True, "cone_tan": 2.0}),
        ("veto width 105 mm", {"veto_width": 105.0}),
        ("acceptance margin 84 mm", {"acceptance_margin": 84.0}),
        ("electron time from hit cluster", {"electron_time": "cluster"}),
        ("electron time from sl fit", {"electron_time": "fit"}),
        ("electron in sl 3 only (up)", {"electron_sl": "top"}),
        ("electron in sl 1 only (down)", {"electron_sl": "bottom"}),
        ("first half of the run", {"time_fraction": (0.0, 0.5)}),
        ("second half of the run", {"time_fraction": (0.5, 1.0)}),
        ("x < 1050 mm", {"x_range": (-np.inf, half)}),
        ("x >= 1050 mm", {"x_range": (half, np.inf)}),
        ("|tan alpha| < 0.3", {"tan_alpha_range": (0.0, 0.3)}),
        ("|tan alpha| >= 0.3", {"tan_alpha_range": (0.3, np.inf)}),
        ("isolation 20 us", {"isolation": 20.0}),
        ("NULL: through-going muons", {"candidates": "through_going"}),
        ("NULL: random times", {"candidates": "random"}),
    ]

def parse_range(text):
    low, high = text.split(",")
    return (float(low), float(high))

@mpl.rc_context({'font.family': 'sans-serif', 'font.size': 16})
def main():
    parser = argparse.ArgumentParser(description="Muon lifetime: stopping muons in the chamber and their delayed decay electrons.")
    parser.add_argument("--dt_hits_file", type=str, required=True, help="input file path: dt hits (.root)")
    parser.add_argument("--sl_fits_file", type=str, required=True, help="input file path: sl fits (.root), e.g. sl_fits_cut.root")
    parser.add_argument("--cuts", type=str, default="impossible,==,0;chi2/ndf,<,20", help="cuts on the sl fits, format \"key1,operator1,value1;...\"")
    # selection
    parser.add_argument("--acceptance_margin", type=float, default=42, help="extrapolated track must be this far (mm) inside the bottom superlayer")
    parser.add_argument("--no_theta", action="store_true", help="do not require a theta superlayer fit (no check of the y acceptance)")
    parser.add_argument("--veto_width", type=float, default=63, help="a bottom superlayer hit closer than this (mm) to the track vetoes the candidate")
    # clusters
    parser.add_argument("--search_radius", type=float, default=150, help="delayed hits: max distance (mm) in x from the track between the superlayers")
    parser.add_argument("--dt_window", type=float, default=20, help="time window around the muon t0 for delayed hits: +- this value in us")
    parser.add_argument("--min_cluster_hits", type=int, default=2, help="min number of hits of a delayed cluster (within the max drift time)")
    parser.add_argument("--min_cluster_cells", type=int, default=1,
                        help="min number of different cells of a delayed cluster (2: a single cell pulsing twice is no cluster)")
    parser.add_argument("--reject_both_sl", action="store_true",
                        help="reject electron candidates with hits in both phi superlayers (a particle crossing the chamber, e.g. another muon)")
    parser.add_argument("--cone_tan", type=float, default=0,
                        help="electron window: every electron hit must be reachable on a straight line with |tan(angle)| <= this value "
                             "from some point of the muon track in the gap, plus half a cell (0: off)")
    parser.add_argument("--electron_time", type=str, default="cluster", choices=["cluster", "fit"],
                        help="electron time from the first hit of a hit cluster, or from the t0 of an sl fit of the electron")
    parser.add_argument("--electron_fit_cuts", type=str, default="impossible,==,0;chi2/ndf,<,50",
                        help="cuts on the sl fits used as electrons (--electron_time fit), looser than for muons: electrons scatter")
    parser.add_argument("--electron_sl", type=str, default="both", choices=["both", "top", "bottom"], help="superlayers used for the delayed clusters")
    # fit
    parser.add_argument("--bin_width", type=float, default=0.25, help="bin width of the dt histogram in us")
    parser.add_argument("--fit_start", type=float, default=1.0, help="fit range starts at this dt in us (after the muon's own hits)")
    parser.add_argument("--fit_end", type=float, default=None, help="fit range ends at this dt in us (default: --dt_window)")
    parser.add_argument("--side_band_end", type=float, default=-10, help="side band for the accidental level: dt < this value in us")
    parser.add_argument("--fix_C", action="store_true", help="fix the flat background C to the side band")
    parser.add_argument("--two_component", action="store_true", help="also fit mu+ / mu- with fixed lifetimes (free: charge ratio)")
    # checks
    parser.add_argument("--candidates", type=str, default="stopping", choices=["stopping", "through_going", "random"],
                        help="stopping muons, or for null tests: through-going muons / random times")
    parser.add_argument("--n_null", type=int, default=200000, help="max number of through-going muons used in the null test")
    parser.add_argument("--isolation", type=float, default=0, help="no other through-going muon within +- this time in us (0: off)")
    parser.add_argument("--time_fraction", type=str, default="0,1", help="only muons in this fraction of the run, e.g. \"0,0.5\"")
    parser.add_argument("--x_range", type=str, default="-inf,inf", help="only candidates with x (top of the gap) in this range in mm")
    parser.add_argument("--tan_alpha_range", type=str, default="0,inf", help="only candidates with |tan alpha| in this range")
    parser.add_argument("--scan", action="store_true", help="run the list of variations and write a table (muon_lifetime_scan.csv)")
    parser.add_argument("--seed", type=int, default=1, help="random seed (null tests)")
    parser.add_argument("--n_displays", type=int, default=5, help="event displays of candidates with a delayed cluster in [fit_start, 10 us]")
    parser.add_argument("--log_scale", action="store_true", help="log scale of the candidate histograms")
    parser.add_argument("--n_bins", type=int, default=50, help="number of bins of the candidate histograms")
    plot_utils.add_plot_arguments(parser)
    args = parser.parse_args()
    plot_utils.check_plot_arguments(parser, args)

    root_utils.check_input_file(args.dt_hits_file)
    root_utils.check_input_file(args.sl_fits_file)

    cfg = {
        "acceptance_margin": args.acceptance_margin, "no_theta": args.no_theta, "veto_width": args.veto_width,
        "search_radius": args.search_radius, "dt_window": args.dt_window, "min_cluster_hits": args.min_cluster_hits, "min_cluster_cells": args.min_cluster_cells,
        "reject_both_sl": args.reject_both_sl, "cone_tan": args.cone_tan,
        "electron_sl": args.electron_sl, "electron_time": args.electron_time, "bin_width": args.bin_width, "fit_start": args.fit_start,
        "fit_end": args.fit_end if args.fit_end is not None else args.dt_window, "side_band_end": args.side_band_end,
        "fix_C": args.fix_C, "two_component": args.two_component, "candidates": args.candidates, "n_null": args.n_null,
        "isolation": args.isolation, "time_fraction": parse_range(args.time_fraction), "x_range": parse_range(args.x_range),
        "tan_alpha_range": parse_range(args.tan_alpha_range), "n_displays": args.n_displays,
    }
    rng = np.random.default_rng(args.seed)

    data = load_data(args)
    selections = {}
    plot_muon_pairs(data, args)

    ### nominal configuration (as given by the arguments)
    res, displays, counts = run_config(data, selections, cfg, rng)
    if not cfg["no_theta"]:
        log(f"top superlayer muons without theta fit: {counts['no_theta']:,}, leaving the bottom superlayer acceptance in y: {counts['outside_y']:,}")
    log(f"top superlayer muons crossing the bottom superlayer acceptance through live cells: {counts['accepted']:,}")
    log(f"  with a bottom superlayer fit: {counts['bottom_fit']:,}, with bottom hits only: {counts['bottom_hits']:,}")
    log(f"  stopping muon candidates (no bottom hit): {counts['stopping']:,} = {100 * counts['stopping'] / max(counts['accepted'], 1):.2f} % "
        f"({counts['stopping'] / data['duration']:.3f} Hz)")
    log_result(res, cfg, f"{cfg['candidates']} muons")
    plot_dt(res, cfg, "" if cfg["candidates"] == "stopping" else f"null test: {cfg['candidates']}", "muon_lifetime_dt", args)

    ### where and at which angle the candidates are (fakes from dead cells / edges show up as peaks)
    stop_idx = selections[(cfg["acceptance_margin"], cfg["veto_width"], cfg["no_theta"])][0]
    top = data["top"]
    x_cand = fit_h_at_z(data["top_sl"], top["wi3"][stop_idx], top["x0"][stop_idx], top["tan_alpha"][stop_idx],
                        dt_chamber_utils.layer_z(data["top_sl"], 0), data["h_table"], data["z_table"])
    plot_utils.plot_histogram(x_cand, "muon_lifetime_candidates_x", args, xlabel="$x$ of the candidate at the top of the gap [mm]",
                              title="Stopping muon candidates", edges=np.arange(-100, 2200, 42))
    plot_utils.plot_histogram(top["tan_alpha"][stop_idx], "muon_lifetime_candidates_tan_alpha", args, xlabel=r"$\tan\alpha$ (sl 3 fit)",
                              title="Stopping muon candidates", edges=np.linspace(-1.5, 1.5, 61))
    for k in range(len(displays)):
        log(f"event display {k}: muon t0 = {displays[k]['muon']['t0']:.0f} TU, electron ({cfg['electron_time']}) at {displays[k]['dt_us']:.2f} us")
        plot_candidate(data, displays[k], cfg, f"muon_lifetime_candidate_{k}", args)

    ### scan of variations
    if args.scan:
        log("###### scan of variations (each changes one setting of the nominal configuration)")
        rows = []
        ref = None
        for name, changes in scan_variations(cfg):
            cfg_var = copy.deepcopy(cfg)
            cfg_var["two_component"] = False
            cfg_var["n_displays"] = 0
            cfg_var.update(changes)
            res_var, _, _ = run_config(data, selections, cfg_var, rng)
            log_result(res_var, cfg_var, name)
            if name.startswith("NULL"):
                plot_dt(res_var, cfg_var, f"null test: {cfg_var['candidates']}", f"muon_lifetime_dt_null_{cfg_var['candidates']}", args)
            row = {"variation": name, "n_muons": res_var["n_muons"], "excess": res_var["excess"], "err_excess": res_var["err_excess"],
                   "excess_percent": 100 * res_var["excess"] / max(res_var["n_muons"], 1), "C_side": res_var["C_side"],
                   "tau": np.nan, "err_tau": np.nan, "C": np.nan, "deviance": np.nan, "ndf": np.nan, "shift_nominal_err": np.nan, "shift_sigma": np.nan}
            if res_var["fit_ok"]:
                row.update({"tau": res_var["tau"], "err_tau": res_var["err_tau"], "C": res_var["C"],
                            "deviance": res_var["deviance"], "ndf": res_var["ndf"]})
            if name == "nominal":
                ref = row
            elif res_var["fit_ok"] and ref is not None and not name.startswith("NULL"):
                row["shift_nominal_err"] = (row["tau"] - ref["tau"]) / ref["err_tau"]
                if name in MUON_SUBSET_VARIATIONS:
                    # the samples overlap: the statistical error of the difference is ~ sqrt(|err^2 - err_nominal^2|)
                    err_diff = np.sqrt(abs(row["err_tau"]**2 - ref["err_tau"]**2))
                    if err_diff > 0:
                        row["shift_sigma"] = (row["tau"] - ref["tau"]) / err_diff
            rows.append(row)

        log("###### scan summary")
        log(f"  {'variation':32s} {'muons':>9s} {'tau [us]':>16s} {'d/err0':>7s} {'shift':>8s} {'C':>7s} {'C side':>7s} {'dev/ndf':>11s} {'excess [%]':>12s}")
        for row in rows:
            tau_text = f"{row['tau']:.3f}+-{row['err_tau']:.3f}" if np.isfinite(row["tau"]) else "-"
            shift_text = f"{row['shift_sigma']:+.1f}s" if np.isfinite(row["shift_sigma"]) else ""
            shift0_text = f"{row['shift_nominal_err']:+.2f}" if np.isfinite(row["shift_nominal_err"]) else ""
            dev_text = f"{row['deviance']:.0f}/{row['ndf']:.0f}" if np.isfinite(row["deviance"]) else ""
            c_text = f"{row['C']:.2f}" if np.isfinite(row["C"]) else ""
            log(f"  {row['variation']:32s} {row['n_muons']:9,d} {tau_text:>16s} {shift0_text:>7s} {shift_text:>8s} {c_text:>7s} {row['C_side']:7.2f} "
                f"{dev_text:>11s} {row['excess_percent']:+11.2f}")
        log("  d/err0: (tau - tau_nominal) / err_nominal")
        log("  shift: (tau - tau_nominal) / sqrt(|err^2 - err_nominal^2|), the statistical spread expected for a subset of the nominal muons;")
        log("         only given for subsets (cuts, halves, isolation). For the other variations use d/err0, which should be below ~1.")
        log("  With ~25 variations, one or two at ~2 sigma are expected by chance.")
        log("  NULL rows: the excess over the side band must be compatible with 0 (no decays)")
        if args.store_plots is not None:
            os.makedirs(args.store_plots, exist_ok=True)
            path = os.path.join(args.store_plots, "muon_lifetime_scan.csv")
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                for row in rows:
                    writer.writerow(row)
            log(f"stored {path}")

    plot_utils.show_figures(args)

if __name__ == "__main__":
    main()
    log("###### Done.")