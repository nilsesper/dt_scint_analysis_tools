#################################################################
### muon decay search: muons seen only in the top superlayer, and a hit cluster near them later
# A muon that is fitted in the top superlayer (--stop_sl, default SL 3) but leaves no hit in the other superlayers has
# probably stopped in or just below it. Its decay electron then gives hits near the end of the track, microseconds later:
# the time difference to the muon t0 is exponential with the muon lifetime (mu+: 2.197 us; mu-: shorter, captured in the
# aluminium), on top of a flat background of random clusters.
# Selection of the muons (--muon_sample stopping), from the sl fits (e.g. after all cuts) and the dt hits:
#   - a fit in --stop_sl, and no other sl fit (any superlayer) within --veto_ns of its t0
#   - no dt hit in any other superlayer from t0 - --veto_before_ns to t0 + --min_dt_ns (the passage of the muon)
#   - (unless --no_acceptance_check) the track, extrapolated to the middle of every other superlayer, is inside its
#     horizontal range: otherwise the muon may have left the chamber at the side instead of stopping
# (Not "the hit group has no other fit / no other hits": a decay within ~2 us belongs to the same hit group, and its hits
# in another superlayer would remove exactly the short decay times.)
# The decay electron is searched from t0 + --min_dt_ns to t0 + --max_dt_ns, close to the track, as (--decay):
#   cluster: dt hits of --decay_sls; phi superlayers: |x of the wire - x of the track (extrapolated) at the height of the wire|
#            <= --max_distance_mm; theta superlayer: no x information, all its hits count (none with --no_theta).
#            The first --min_cluster_hits of these hits within --cluster_window_ns form the cluster;
#            delta t = ts of its first hit - t0 of the muon. A muon with a hit close to the track (any superlayer) in
#            the --cluster_window_ns before t0 + --min_dt_ns is left out: activity which started before the fit range
#            (a decay shortly before, late hits of the muon) would otherwise give a cluster at the start of the range.
#   fit:     an sl fit (from --fits_file, so after the same cuts) in one of --decay_sls; phi superlayers: |x of the decay
#            fit at the wire of its layer 3 - x of the muon track at that height| <= --max_distance_mm; theta
#            superlayer: all fits count (none with --no_theta). The first such fit is the decay;
#            delta t = t0 of the decay fit - t0 of the muon (better time resolution than the first hit of a cluster,
#            and much less random background, but fewer decays: the electron has to cross 4 layers). delta t is fitted with --n_components exponentials and a constant (binned Poisson likelihood,
# dtscint/histogram/exponential_fit.py) in --min_dt_ns ... --max_dt_ns.
# Plots (in <store_plots>/dt_sl_fit_muon_decay/):
#   <file>_muon_decay_delta_t     delta t with the fit (log scale) and the pulls
#   <file>_muon_decay_distance    x of the first phi hit of the cluster / of the decay fit - x of the muon track
# (file names with _fit for --decay fit)
# All fits are read once (t0, sl and the tracks of the fits in --stop_sl and --decay_sls), the dt hits once, in chunks of
# --chunk_size rows.
#################################################################

import argparse
import os
import sys
import numpy as np

import dtscint.plot.utils as plot_utils
plot_utils.setup_backend(show_plots="--show_plots" in sys.argv)
import matplotlib.pyplot as plt

import dtscint.dt.sl_fit as sl_fit
import dtscint.format.dt_hit as dt_hit_format
import dtscint.format.dt_sl_fit as sl_fit_format
import dtscint.format.timestamp as timestamp_format
import dtscint.geometry.dt_cells as dt_cells
import dtscint.histogram.exponential_fit as exponential_fit
import dtscint.rootfile.load as root_load
from dtscint.terminal.output import log

# ---------------------------------------------------------------

SUBDIR = "dt_sl_fit_muon_decay"
PHI_SLS = np.array([sl for sl in dt_cells.superlayers() if dt_cells.orientation(sl) == "phi"])
COMPONENT_COLORS = ["tab:orange", "tab:green", "tab:purple", "tab:brown"]

### wire positions of all cells: (wire_h, wire_z)[sl, ly, wi] (h: position along the measured axis), nan for no cell
def wire_tables():
    n_wires = 0
    for sl in dt_cells.superlayers():
        for ly in dt_cells.layers(sl):
            n_wires = max(n_wires, max(dt_cells.wires(sl, ly)) + 1)
    n_sl = max(dt_cells.superlayers()) + 1
    wire_h = np.full((n_sl, 4, n_wires), np.nan)
    wire_z = np.full((n_sl, 4, n_wires), np.nan)
    for sl in dt_cells.superlayers():
        for ly in dt_cells.layers(sl):
            for wi in dt_cells.wires(sl, ly):
                wire_h[sl, ly, wi], wire_z[sl, ly, wi] = dt_cells.wire_position(sl, ly, wi)
    return wire_h, wire_z

### the muon candidates: fits in stop_sl without another fit within veto_ns, track inside the acceptance
# returns ({"t0", "x3", "z3", "tan_alpha"} sorted by t0, numbers of the selection steps,
#          the fits of the decay superlayers {"t0", "sl", "x3", "z3"} sorted by t0, x3 = nan for theta superlayers, and
#          "isolation_t0": the sorted t0 of the fits of the isolation superlayers)
def select_muons(args, label, wire_h, wire_z):
    n_fits = root_load.number_of_rows(args.fits_file, sl_fit_format.TREE)
    t0_parts = []
    sl_parts = []
    candidate_parts = {"t0": [], "x3": [], "z3": [], "tan_alpha": []}
    decay_parts = {"t0": [], "sl": [], "x3": [], "z3": []}
    isolation_parts = []
    for start in range(0, n_fits, args.chunk_size):
        stop = min(start + args.chunk_size, n_fits)
        fits = root_load.read_tree(args.fits_file, sl_fit_format.TREE, branches=["sl", "t0", "x0", "tan_alpha", "wi"], start=start, stop=stop)
        t0_parts.append(fits["t0"].astype(np.float64))
        sl_parts.append(fits["sl"].astype(np.int64))
        rows = np.flatnonzero(fits["sl"] == args.stop_sl)
        # track in the chamber frame: x(z) = x3 + (z - z3) * tan_alpha, (x3 - x0, z3): wire of layer 3
        wi3 = fits["wi"][rows, sl_fit.REFERENCE_LAYER].astype(np.int64)
        x3 = wire_h[args.stop_sl, sl_fit.REFERENCE_LAYER, wi3] + fits["x0"][rows]
        z3 = wire_z[args.stop_sl, sl_fit.REFERENCE_LAYER, wi3]
        candidate_parts["t0"].append(fits["t0"][rows].astype(np.float64))
        candidate_parts["x3"].append(x3)
        candidate_parts["z3"].append(z3)
        candidate_parts["tan_alpha"].append(fits["tan_alpha"][rows].astype(np.float64))
        # fits of the decay superlayers and of the isolation superlayers (only kept with --decay fit)
        if args.decay == "fit":
            isolation_parts.append(fits["t0"][np.isin(fits["sl"], args.isolation_sls)].astype(np.float64))
            rows = np.flatnonzero(np.isin(fits["sl"], args.decay_sls))
            sl = fits["sl"][rows].astype(np.int64)
            wi3 = fits["wi"][rows, sl_fit.REFERENCE_LAYER].astype(np.int64)
            x3 = wire_h[sl, sl_fit.REFERENCE_LAYER, wi3] + fits["x0"][rows]
            decay_parts["t0"].append(fits["t0"][rows].astype(np.float64))
            decay_parts["sl"].append(sl)
            decay_parts["x3"].append(np.where(np.isin(sl, PHI_SLS), x3, np.nan).astype(np.float32))
            decay_parts["z3"].append(wire_z[sl, sl_fit.REFERENCE_LAYER, wi3].astype(np.float32))
        log(f"[{label}] fits {start:,} - {stop - 1:,} read")
    all_t0 = np.concatenate(t0_parts)
    all_sl = np.concatenate(sl_parts)
    muons = {}
    for key in candidate_parts:
        muons[key] = np.concatenate(candidate_parts[key])
    numbers = {"fits in the stop superlayer": len(muons["t0"])}

    veto_tu = args.veto_ns / timestamp_format.TU_NS
    if args.muon_sample == "stopping":
        # no other fit within veto_ns: the fit itself is the only one in [t0 - veto, t0 + veto]
        sorted_t0 = np.sort(all_t0)
        n_around = np.searchsorted(sorted_t0, muons["t0"] + veto_tu, side="right") - np.searchsorted(sorted_t0, muons["t0"] - veto_tu, side="left")
        selected = n_around == 1
        numbers[f"without another fit within {args.veto_ns:g} ns"] = int(np.count_nonzero(selected))
    else:
        # through-going: a fit in every other superlayer within veto_ns
        selected = np.ones(len(muons["t0"]), dtype=bool)
        for sl in dt_cells.superlayers():
            if sl == args.stop_sl:
                continue
            t0_of_sl = np.sort(all_t0[all_sl == sl])
            n_around = np.searchsorted(t0_of_sl, muons["t0"] + veto_tu, side="right") - np.searchsorted(t0_of_sl, muons["t0"] - veto_tu, side="left")
            selected &= n_around >= 1
        numbers[f"with a fit in every other superlayer within {args.veto_ns:g} ns"] = int(np.count_nonzero(selected))
    if not args.no_acceptance_check:
        for sl in dt_cells.superlayers():
            if sl == args.stop_sl:
                continue
            low, size = dt_cells.superlayer_box(sl)
            z_middle = low[dt_cells.Z] + size[dt_cells.Z] / 2
            x_there = muons["x3"] + (z_middle - muons["z3"]) * muons["tan_alpha"]
            selected &= (x_there >= low[dt_cells.X]) & (x_there <= low[dt_cells.X] + size[dt_cells.X])
        numbers["pointing into the other superlayers"] = int(np.count_nonzero(selected))
    order = np.argsort(muons["t0"][selected], kind="stable")
    for key in muons:
        muons[key] = muons[key][selected][order]
    # control: the search starts at t0 + shift
    muons["t0"] = muons["t0"] + args.shift_us * 1e3 / timestamp_format.TU_NS
    decay_fits = {}
    if args.decay == "fit":
        for key in decay_parts:
            decay_fits[key] = np.concatenate(decay_parts[key])
        order = np.argsort(decay_fits["t0"], kind="stable")
        for key in decay_fits:
            decay_fits[key] = decay_fits[key][order]
        decay_fits["isolation_t0"] = np.sort(np.concatenate(isolation_parts)) if len(isolation_parts) > 0 else np.zeros(0)
    return muons, numbers, decay_fits

### for ranges [low[i], high[i]): (owner i of every element, index of every element), all ranges after each other
def ranges_to_indices(low, high):
    counts = high - low
    owner = np.repeat(np.arange(len(low)), counts)
    offsets = np.concatenate(([0], np.cumsum(counts)[:-1]))
    index = np.arange(int(np.sum(counts))) + np.repeat(low - offsets, counts)
    return owner, index

### True for the muons with a dt hit in another superlayer than stop_sl in [t0 - before, t0 + min_dt) (hits sorted by ts)
def veto_muons(muons, hits, args, before_tu, min_dt_tu, shift_tu):
    ts = hits["ts"].astype(np.int64)
    other = np.concatenate(([0], np.cumsum(hits["sl"] != args.stop_sl)))   # cumulative number of hits of other superlayers
    t0 = muons["t0"] - shift_tu   # the real passage of the muon (control: --shift_us)
    low = np.searchsorted(ts, t0 - before_tu, side="left")
    high = np.searchsorted(ts, t0 + min_dt_tu, side="left")
    return (other[high] - other[low]) > 0

### decay cluster of all given muons at once, in the hits (sorted by ts), see the top of the file; muons with vetoed
# are skipped. returns {"muon": index of the muon, "delta_ns", "distance_mm" (first phi hit, nan if none),
# "sl_bits" (bit sl set for every superlayer of the cluster hits), "early": index of the muons left out because of a
# near hit just before t0 + min_dt (not in the other entries)}
def find_clusters(muons, vetoed, hits, wire_h, wire_z, args, min_dt_tu, max_dt_tu, window_tu, isolation_tu):
    ts = hits["ts"].astype(np.int64)
    sl_all = hits["sl"].astype(np.int64)
    isolation_hits = np.concatenate(([0], np.cumsum(np.isin(sl_all, args.isolation_sls))))   # cumulative number
    # all (muon, hit) pairs of the search windows of the muons which are not vetoed; the window starts window_tu early,
    # to see clusters which start before t0 + min_dt
    low = np.searchsorted(ts, muons["t0"] + min_dt_tu - window_tu, side="left")
    high = np.searchsorted(ts, muons["t0"] + max_dt_tu + window_tu, side="right")   # a cluster may end after max_dt
    high = np.where(vetoed, low, high)
    owner, index = ranges_to_indices(low, high)
    sl = sl_all[index]
    ly = hits["ly"][index].astype(np.int64)
    wi = hits["wi"][index].astype(np.int64)
    is_phi = np.isin(sl, PHI_SLS)
    z = wire_z[sl, ly, wi]
    distance = wire_h[sl, ly, wi] - (muons["x3"][owner] + (z - muons["z3"][owner]) * muons["tan_alpha"][owner])
    near = np.where(is_phi, np.abs(distance) <= args.max_distance_mm, not args.no_theta)
    # muons with a near hit (any superlayer) before t0 + min_dt: left out
    before_range = near & (ts[index] < muons["t0"][owner] + min_dt_tu)
    early_muons = np.unique(owner[before_range])
    # the cluster: near hits of the decay superlayers in the range, of the other muons
    near &= np.isin(sl, args.decay_sls) & ~np.isin(owner, early_muons)
    owner, index, sl, is_phi, distance = owner[near], index[near], sl[near], is_phi[near], distance[near]

    # first cluster of every muon: n consecutive near hits of the same muon within the window (pairs are sorted by
    # muon and, within a muon, by time)
    n = args.min_cluster_hits
    clusters = {"muon": np.zeros(0, dtype=np.int64), "delta_ns": np.zeros(0), "distance_mm": np.zeros(0), "sl_bits": np.zeros(0, dtype=np.int64),
                "early": early_muons}
    if len(owner) < n:
        return clusters
    t = ts[index]
    starts = np.arange(len(owner) - n + 1)
    is_start = (owner[starts + n - 1] == owner[starts]) & (t[starts + n - 1] - t[starts] <= window_tu)
    candidates = starts[is_start]
    candidates = candidates[t[candidates] <= muons["t0"][owner[candidates]] + max_dt_tu]   # only its first hit must be in the range
    # isolation: no hit of the isolation superlayers within +- isolation_tu of the first hit of the cluster
    if len(args.isolation_sls) > 0:
        iso_start = np.maximum(t[candidates] - isolation_tu, muons["t0"][owner[candidates]] + min_dt_tu)
        low_iso = np.searchsorted(ts, iso_start, side="left")
        high_iso = np.searchsorted(ts, t[candidates] + isolation_tu, side="right")
        candidates = candidates[(isolation_hits[high_iso] - isolation_hits[low_iso]) == 0]
    muon_of_cluster, first_of_muon = np.unique(owner[candidates], return_index=True)
    first = candidates[first_of_muon]
    clusters["muon"] = muon_of_cluster
    clusters["delta_ns"] = (t[first] - muons["t0"][muon_of_cluster]) * timestamp_format.TU_NS
    clusters["distance_mm"] = np.full(len(first), np.nan)
    clusters["sl_bits"] = np.zeros(len(first), dtype=np.int64)
    for k in range(n):
        clusters["sl_bits"] |= np.left_shift(1, sl[first + k])
        take = np.isnan(clusters["distance_mm"]) & is_phi[first + k]
        clusters["distance_mm"][take] = distance[first + k][take]
    return clusters

### decay fit of all muons at once: the first fit of the decay superlayers in [t0 + min_dt, t0 + max_dt] close to the
# track; muons with searched = False are skipped. returns the same dict as find_clusters
def find_decay_fits(muons, searched, decay_fits, args, min_dt_tu, max_dt_tu, isolation_tu):
    low = np.searchsorted(decay_fits["t0"], muons["t0"] + min_dt_tu, side="left")
    high = np.searchsorted(decay_fits["t0"], muons["t0"] + max_dt_tu, side="right")
    high = np.where(searched, high, low)
    owner, index = ranges_to_indices(low, high)
    sl = decay_fits["sl"][index]
    is_phi = np.isin(sl, PHI_SLS)
    z3 = decay_fits["z3"][index].astype(np.float64)
    distance = decay_fits["x3"][index].astype(np.float64) - (muons["x3"][owner] + (z3 - muons["z3"][owner]) * muons["tan_alpha"][owner])
    near = np.where(is_phi, np.abs(distance) <= args.max_distance_mm, not args.no_theta)
    # isolation: no fit of the isolation superlayers (other than the decay fit itself) within +- isolation_tu
    if len(args.isolation_sls) > 0:
        t0 = decay_fits["t0"][index]
        iso_start = np.maximum(t0 - isolation_tu, muons["t0"][owner] + min_dt_tu)
        n_isolation = (np.searchsorted(decay_fits["isolation_t0"], t0 + isolation_tu, side="right")
                       - np.searchsorted(decay_fits["isolation_t0"], iso_start, side="left"))
        n_isolation -= np.isin(sl, args.isolation_sls).astype(np.int64)
        near &= n_isolation == 0
    owner, index, sl, distance = owner[near], index[near], sl[near], distance[near]
    # pairs are sorted by muon and, within a muon, by t0: the first pair of a muon is its first decay fit
    muon_of_decay, first = np.unique(owner, return_index=True)
    decays = {}
    decays["muon"] = muon_of_decay
    decays["delta_ns"] = (decay_fits["t0"][index[first]] - muons["t0"][muon_of_decay]) * timestamp_format.TU_NS
    decays["distance_mm"] = np.where(np.isin(sl[first], PHI_SLS), distance[first], np.nan)
    decays["sl_bits"] = np.left_shift(1, sl[first])
    return decays

def main():
    parser = argparse.ArgumentParser(description="Muon decay search: muons seen only in the top superlayer and a hit cluster near them later.")
    parser.add_argument("--fits_file", type=str, required=True, help="input file path: sl fits (.root), e.g. after all cuts")
    parser.add_argument("--dt_hit_file", type=str, required=True, help="input file path: dt hits (.root) the fits were made of")
    parser.add_argument("--stop_sl", type=int, default=3, help="superlayer of the muon fit (the top one)")
    parser.add_argument("--muon_sample", type=str, default="stopping", choices=["stopping", "through_going"],
                        help="stopping: only in --stop_sl (the search); through_going: with fits in all other superlayers (control)")
    parser.add_argument("--shift_us", type=float, default=0.0, help="control: search from t0 + shift (random times), delta t from the shifted t0 (us)")
    parser.add_argument("--veto_ns", type=float, default=1000, help="no other sl fit within this time (ns) of the t0 of the muon")
    parser.add_argument("--veto_before_ns", type=float, default=100,
                        help="no dt hit in another superlayer from t0 - this (ns) to t0 + --min_dt_ns")
    parser.add_argument("--no_acceptance_check", action="store_true", help="do not require the track to point into the other superlayers")
    parser.add_argument("--min_dt_ns", type=float, default=1000, help="cluster search and fit: from t0 + this (ns), after the hits of the muon itself")
    parser.add_argument("--max_dt_ns", type=float, default=20000, help="cluster search and fit: up to t0 + this (ns)")
    parser.add_argument("--decay", type=str, default="cluster", choices=["cluster", "fit"], help="decay electron: a cluster of dt hits or an sl fit")
    parser.add_argument("--decay_sls", type=int, nargs="+", default=[2, 3], help="superlayers of the decay hits (cluster) / of the decay fit (fit)")
    parser.add_argument("--max_distance_mm", type=float, default=100,
                        help="phi superlayers: largest distance of a cluster hit (wire) / decay fit from the extrapolated muon track (mm)")
    parser.add_argument("--no_theta", action="store_true", help="hits / fits of the theta superlayer do not count for the decay")
    parser.add_argument("--isolation_sls", type=int, nargs="*", default=[],
                        help="no dt hit (cluster) / sl fit (fit) in these superlayers within +- --isolation_ns of the decay, e.g. 1")
    parser.add_argument("--isolation_ns", type=float, default=1000, help="time window of the isolation (ns)")
    parser.add_argument("--min_cluster_hits", type=int, default=3, help="hits of a cluster")
    parser.add_argument("--cluster_window_ns", type=float, default=500, help="the hits of a cluster are within this time (ns)")
    parser.add_argument("--bin_ns", type=float, default=200, help="bin width of delta t (ns)")
    parser.add_argument("--n_components", type=int, default=1, help="number of exponentials of the fit (plus a constant)")
    parser.add_argument("--fixed_tau_us", type=float, nargs="+", default=None,
                        help="fixed lifetimes (us), one per component, e.g. 0.880 2.197; only the numbers of decays are fitted")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of rows read at once")
    plot_utils.add_plot_arguments(parser)
    args = parser.parse_args()
    plot_utils.check_plot_arguments(parser, args)

    label = "muon decay"
    root_load.check_input_file(args.fits_file)
    root_load.check_input_file(args.dt_hit_file)
    file_name = os.path.splitext(os.path.basename(args.fits_file))[0]
    log(f"[{label}] START fits \"{args.fits_file}\", dt hits \"{args.dt_hit_file}\", muons in SL {args.stop_sl}")

    wire_h, wire_z = wire_tables()
    muons, numbers, decay_fits = select_muons(args, label, wire_h, wire_z)
    decay_name = "clusters" if args.decay == "cluster" else "decay fits"
    if args.decay == "fit":
        log(f"[{label}] {len(decay_fits['t0']):,} fits in SL {', '.join(str(sl) for sl in args.decay_sls)} as decay candidates")
    for step, number in numbers.items():
        log(f"[{label}] muon selection: {number:,} {step}")
    n_muons = len(muons["t0"])

    # cluster search: the dt hits chunk by chunk; the hits of the last max_dt of a chunk are kept for the next one
    min_dt_tu = args.min_dt_ns / timestamp_format.TU_NS
    max_dt_tu = args.max_dt_ns / timestamp_format.TU_NS
    window_tu = args.cluster_window_ns / timestamp_format.TU_NS
    before_tu = args.veto_before_ns / timestamp_format.TU_NS
    isolation_tu = args.isolation_ns / timestamp_format.TU_NS if len(args.isolation_sls) > 0 else 0.0
    reach_tu = max_dt_tu + max(window_tu, isolation_tu)   # the hits of a muon are needed up to t0 + reach
    shift_tu = args.shift_us * 1e3 / timestamp_format.TU_NS
    n_hits = root_load.number_of_rows(args.dt_hit_file, dt_hit_format.TREE)
    delta_parts = []
    distance_parts = []
    sl_bits_parts = []
    vetoed = np.zeros(n_muons, dtype=bool)
    n_early = 0
    next_muon = 0
    kept = None
    for start in range(0, n_hits, args.chunk_size):
        stop = min(start + args.chunk_size, n_hits)
        hits = root_load.read_tree(args.dt_hit_file, dt_hit_format.TREE, branches=["ts", "sl", "ly", "wi"], start=start, stop=stop)
        if kept is not None:
            for branch in hits:
                hits[branch] = np.concatenate((kept[branch], hits[branch]))
        ts_end = int(hits["ts"][-1])
        # the muons whose search window ends within these hits (all at the last chunk)
        if stop == n_hits:
            last_muon = n_muons
        else:
            last_muon = int(np.searchsorted(muons["t0"], ts_end - reach_tu, side="right"))
        if last_muon > next_muon:
            chunk_muons = {}
            for key in muons:
                chunk_muons[key] = muons[key][next_muon:last_muon]
            if args.muon_sample == "stopping":
                chunk_vetoed = veto_muons(chunk_muons, hits, args, before_tu, min_dt_tu, shift_tu)
            else:   # through-going muons have hits in the other superlayers by definition
                chunk_vetoed = np.zeros(last_muon - next_muon, dtype=bool)
            vetoed[next_muon:last_muon] = chunk_vetoed
            if args.decay == "cluster":
                clusters = find_clusters(chunk_muons, chunk_vetoed, hits, wire_h, wire_z, args, min_dt_tu, max_dt_tu, window_tu,
                                         isolation_tu)
                n_early += len(clusters["early"])
                delta_parts.append(clusters["delta_ns"])
                distance_parts.append(clusters["distance_mm"])
                sl_bits_parts.append(clusters["sl_bits"])
            next_muon = last_muon
        keep = hits["ts"] >= ts_end - reach_tu - max(before_tu + shift_tu, window_tu, isolation_tu)
        kept = {}
        for branch in hits:
            kept[branch] = hits[branch][keep]
        log(f"[{label}] dt hits {start:,} - {stop - 1:,}: {next_muon:,} of {n_muons:,} muons searched")
    if args.decay == "fit":
        decays = find_decay_fits(muons, ~vetoed, decay_fits, args, min_dt_tu, max_dt_tu, isolation_tu)
        delta_parts.append(decays["delta_ns"])
        distance_parts.append(decays["distance_mm"])
        sl_bits_parts.append(decays["sl_bits"])
    n_vetoed = int(np.count_nonzero(vetoed))
    n_muons -= n_vetoed
    if args.muon_sample == "stopping":
        log(f"[{label}] muon selection: {n_muons:,} without a dt hit in another superlayer during the passage ({n_vetoed:,} vetoed)")
    if args.decay == "cluster":
        n_muons -= n_early
        log(f"[{label}] muon selection: {n_muons:,} without a hit near the track in the {args.cluster_window_ns:g} ns before "
            f"t0 + {args.min_dt_ns:g} ns ({n_early:,} left out)")
    delta_ns = np.concatenate(delta_parts) if len(delta_parts) > 0 else np.zeros(0)
    distances = np.concatenate(distance_parts) if len(distance_parts) > 0 else np.zeros(0)
    sl_bits = np.concatenate(sl_bits_parts) if len(sl_bits_parts) > 0 else np.zeros(0, dtype=np.int64)
    cluster_sls = {}
    bits_values, bits_counts = np.unique(sl_bits, return_counts=True)
    for bits, count in zip(bits_values, bits_counts):
        cluster_sls[tuple(sl for sl in dt_cells.superlayers() if int(bits) & (1 << sl))] = int(count)
    decay_text = f"a cluster of >= {args.min_cluster_hits} hits" if args.decay == "cluster" else "a decay fit"
    log(f"[{label}] {len(delta_ns):,} of {n_muons:,} muons with {decay_text} ({100 * len(delta_ns) / max(n_muons, 1):.1f}%)")
    for sls, number in sorted(cluster_sls.items(), key=lambda item: -item[1]):
        log(f"[{label}]   {decay_name} in SL {', '.join(str(sl) for sl in sls)}: {number:,}")

    # fit and plots
    edges = np.arange(args.min_dt_ns, args.max_dt_ns + args.bin_ns / 2, args.bin_ns)
    counts, _ = np.histogram(delta_ns, bins=edges)
    fig, (ax, ax_pull) = plt.subplots(2, 1, figsize=(12, 9), layout="constrained", gridspec_kw={"height_ratios": [1, 0.45]})
    ax.step(edges, np.concatenate((counts, [counts[-1]])), where="post", color="tab:blue", linewidth=1, label=decay_name)
    if np.sum(counts) >= 10 * (2 * args.n_components + 1):
        tau_start = np.geomspace(880, 2197, args.n_components) if args.n_components > 1 else [2197.0]
        fixed_tau = None
        if args.fixed_tau_us is not None:
            if len(args.fixed_tau_us) != args.n_components:
                raise ValueError(f"--fixed_tau_us needs {args.n_components} values (--n_components)")
            fixed_tau = [tau * 1e3 for tau in args.fixed_tau_us]
        fit = exponential_fit.fit_exponentials(edges, counts, args.n_components, with_constant=True, tau_start=tau_start, fixed_tau=fixed_tau)
        total = np.sum(fit["expected"], axis=0)
        ax.step(edges, np.concatenate((total, [total[-1]])), where="post", color="tab:red", linewidth=1.2,
                label=f"fit: {args.n_components} exponential(s) + constant, chi2/ndf {fit['chi2_ndf']:.2f}")
        for k in range(args.n_components):
            component = fit["expected"][k]
            ax.step(edges, np.concatenate((component, [component[-1]])), where="post", color=COMPONENT_COLORS[k % len(COMPONENT_COLORS)],
                    linestyle="--", label=f"tau = {fit['tau'][k] * 1e-3:.3f} {'(fixed)' if fixed_tau is not None else '+- ' + format(fit['err_tau'][k] * 1e-3, '.3f')} us ({fit['n_pairs'][k]:,.0f} {decay_name})")
            log(f"[{label}] component {k + 1}: tau = {fit['tau'][k] * 1e-3:.3f} +- {fit['err_tau'][k] * 1e-3:.3f} us, {fit['n_pairs'][k]:,.0f} {decay_name}")
        background = fit["expected"][args.n_components]
        ax.step(edges, np.concatenate((background, [background[-1]])), where="post", color="0.5", linestyle=":",
                label=f"constant: {fit['n_constant']:,.0f} {decay_name}")
        log(f"[{label}] constant: {fit['n_constant']:,.0f} {decay_name}, chi2/ndf {fit['chi2_ndf']:.2f}")
        pulls = np.where(total > 0, (counts - total) / np.sqrt(np.maximum(total, 1e-12)), 0.0)
        ax_pull.step(edges, np.concatenate((pulls, [pulls[-1]])), where="post", color="tab:blue", linewidth=0.8)
    else:
        log(f"[{label}] too few {decay_name} for the fit")
    ax.set_yscale("log")
    ax.set_ylim(0.5, None)
    ax.set_xlabel("delta t = ts of the first cluster hit - t0 of the muon [ns]" if args.decay == "cluster"
                  else "delta t = t0 of the decay fit - t0 of the muon [ns]")
    ax.set_ylabel(f"{decay_name} / {args.bin_ns:g} ns")
    ax.legend(fontsize=9)
    ax_pull.axhline(0, color="0.5", linewidth=0.8)
    ax_pull.set_xlabel("delta t [ns]")
    ax_pull.set_ylabel("(data - fit) / sqrt(fit)")
    if args.decay == "cluster":
        decay_title = f"{len(delta_ns):,} clusters of >= {args.min_cluster_hits} hits within {args.cluster_window_ns:g} ns"
    else:
        decay_title = f"{len(delta_ns):,} decay fits in SL {', '.join(str(sl) for sl in args.decay_sls)}"
    sample_text = f"muons only in SL {args.stop_sl}" if args.muon_sample == "stopping" else "through-going muons (control)"
    if args.shift_us != 0:
        sample_text += f", t0 shifted by {args.shift_us:g} us (control)"
    fig.suptitle(f"{file_name}: muon decay search, {n_muons:,} {sample_text}, {decay_title}, "
                 f"|dx| <= {args.max_distance_mm:g} mm", fontsize=11)
    name_suffix = "" if args.decay == "cluster" else "_fit"
    if args.muon_sample == "through_going":
        name_suffix += "_through_going"
    if args.shift_us != 0:
        name_suffix += f"_shift_{args.shift_us:g}us"
    plot_utils.save_figure(fig, f"{file_name}_muon_decay{name_suffix}_delta_t", args, subdir=SUBDIR)

    fig, ax = plt.subplots(1, 1, figsize=(12, 6), layout="constrained")
    finite = distances[np.isfinite(distances)]
    ax.hist(finite, bins=np.linspace(-args.max_distance_mm, args.max_distance_mm, 81), histtype="step", linewidth=1.2)
    if args.decay == "cluster":
        ax.set_xlabel("x of the wire of the first phi hit of the cluster - x of the muon track at its height [mm]")
    else:
        ax.set_xlabel("x of the decay fit at the wire of its layer 3 - x of the muon track at this height [mm]")
    ax.set_ylabel(decay_name)
    ax.set_title(f"{file_name}: position of the {decay_name} relative to the muon track", fontsize=11)
    plot_utils.save_figure(fig, f"{file_name}_muon_decay{name_suffix}_distance", args, subdir=SUBDIR)

    plot_utils.show_figures(args)
    log(f"[{label}] DONE.")

if __name__ == "__main__":
    main()
