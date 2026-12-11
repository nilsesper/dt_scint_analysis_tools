#################################################################
### time differences of consecutive superlayer fits: delta t0, with an exponential fit
# The fits are sorted by t0 and delta t0 = t0(next fit) - t0(fit) is histogrammed for
#   SL 1, SL 2, SL 3:  consecutive fits of the same superlayer
#   all SLs:           consecutive fits of the chamber (includes the fits of one muon in different superlayers: small delta)
# For independent muons arriving at a constant rate R, delta t0 is exponential: dN/d(delta) = N R exp(-R delta).
# In --fit_min_us ... --fit_max_us an exponential exp(-delta / tau) is fitted to the delta t0 values (unbinned maximum
# likelihood, truncated to the range); the fitted rate 1 / tau is compared with the mean rate (fits / time span), and the
# chi2 / ndf of the histogram against the fit is printed as a check of the exponential shape. Small delta t0 (fits of the same
# muon, secondary-hit fits, noise) are left out of the fit by --fit_min_us.
# Plots (in <store_plots>/dt_sl_fit_delta_t0/), one per selection, two panels:
#   long range:  0 ... --max_us (us), log scale, with the exponential fit
#   short range: 0 ... --short_range_ns (ns), to see correlated fits at small delta t0
# All t0 and sl are read (16 bytes per fit), in chunks of --chunk_size rows.
#################################################################

import argparse
import os
import sys
import numpy as np
import scipy.optimize as scipy_optimize

import dtscint.plot.utils as plot_utils
plot_utils.setup_backend(show_plots="--show_plots" in sys.argv)
import matplotlib.pyplot as plt

import dtscint.format.dt_sl_fit as sl_fit_format
import dtscint.format.timestamp as timestamp_format
import dtscint.geometry.dt_cells as dt_cells
import dtscint.rootfile.load as root_load
from dtscint.terminal.output import log

# ---------------------------------------------------------------

SUBDIR = "dt_sl_fit_delta_t0"

### log likelihood of an exponential with decay time tau, truncated to [0, length], for the values x (>= 0)
def log_likelihood(tau, x, length):
    return -len(x) * np.log(tau) - len(x) * np.log(1 - np.exp(-length / tau)) - np.sum(x) / tau

### unbinned maximum likelihood fit of an exponential exp(-delta / tau) to the values delta in [fit_min, fit_max]
# (the exponential truncated to this range, so the result does not depend on the binning; for a pure exponential
# tau is exact, unlike a chi2 fit to the histogram with sqrt(N) errors, which is biased by the bins with few entries)
# returns {"tau", "err_tau", "n", "ok"}; err_tau from the curvature of the log likelihood
def fit_exponential(delta, fit_min, fit_max):
    result = {"tau": np.nan, "err_tau": np.nan, "n": 0, "ok": False}
    x = delta[(delta >= fit_min) & (delta <= fit_max)] - fit_min
    length = fit_max - fit_min
    result["n"] = len(x)
    if len(x) < 10:
        return result
    mean = np.mean(x)
    if mean >= length / 2:
        return result   # not falling: no exponential decay in the range

    # maximum likelihood: mean of the truncated exponential = mean of the data
    def mean_difference(tau):
        return tau - length * np.exp(-length / tau) / (1 - np.exp(-length / tau)) - mean
    tau = scipy_optimize.brentq(mean_difference, mean * 1e-3, mean * 1e3)
    step = 1e-3 * tau
    curvature = (log_likelihood(tau + step, x, length) - 2 * log_likelihood(tau, x, length)
                 + log_likelihood(tau - step, x, length)) / step ** 2
    result["tau"] = tau
    result["err_tau"] = 1 / np.sqrt(-curvature) if curvature < 0 else np.nan
    result["ok"] = True
    return result

### expected histogram counts of the fitted exponential in the bins (edges) inside the fit range, and chi2 / ndf
# (Pearson: uncertainties from the expected counts); returns (centers, expected, chi2_ndf)
def expected_counts(fit, edges, counts, fit_min, fit_max):
    length = fit_max - fit_min
    norm = fit["n"] / (1 - np.exp(-length / fit["tau"]))
    inside = (edges[:-1] >= fit_min) & (edges[1:] <= fit_max)
    low = edges[:-1][inside] - fit_min
    high = edges[1:][inside] - fit_min
    expected = norm * (np.exp(-low / fit["tau"]) - np.exp(-high / fit["tau"]))
    used = expected > 0
    chi2 = np.sum((counts[inside][used] - expected[used]) ** 2 / expected[used])
    centers = (edges[:-1][inside] + edges[1:][inside]) / 2
    return centers, expected, chi2 / max(np.count_nonzero(used) - 1, 1)

### step line of a histogram into ax
def draw_step(ax, edges, counts, label):
    ax.step(edges, np.concatenate((counts, [counts[-1]])), where="post", linewidth=1, label=label)

def main():
    parser = argparse.ArgumentParser(description="Time differences of consecutive sl fits (delta t0), with an exponential fit.")
    parser.add_argument("--fits_file", type=str, required=True, help="input file path: sl fits (.root), e.g. after the cuts")
    parser.add_argument("--max_us", type=float, default=None, help="long range: 0 ... max_us (us); default: 8 x the mean delta t0 of SL 1")
    parser.add_argument("--long_bins", type=int, default=200, help="long range: number of bins")
    parser.add_argument("--short_range_ns", type=float, default=5000, help="short range: 0 ... short_range_ns (ns)")
    parser.add_argument("--short_bin_ns", type=float, default=10, help="short range: bin width (ns)")
    parser.add_argument("--fit_min_us", type=float, default=20, help="exponential fit: lower end (us)")
    parser.add_argument("--fit_max_us", type=float, default=None, help="exponential fit: upper end (us); default: end of the long range")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of fits read at once")
    plot_utils.add_plot_arguments(parser)
    args = parser.parse_args()
    plot_utils.check_plot_arguments(parser, args)

    label = "sl fit delta t0"
    root_load.check_input_file(args.fits_file)
    n_fits = root_load.number_of_rows(args.fits_file, sl_fit_format.TREE)
    file_name = os.path.splitext(os.path.basename(args.fits_file))[0]
    log(f"[{label}] START \"{args.fits_file}\" ({n_fits:,} fits)")

    t0_parts = []
    sl_parts = []
    for start in range(0, n_fits, args.chunk_size):
        stop = min(start + args.chunk_size, n_fits)
        fits = root_load.read_tree(args.fits_file, sl_fit_format.TREE, branches=["t0", "sl"], start=start, stop=stop)
        t0_parts.append(fits["t0"].astype(np.float64))
        sl_parts.append(fits["sl"].astype(np.int64))
        log(f"[{label}] fits {start:,} - {stop - 1:,} read")
    t0 = np.concatenate(t0_parts)
    sl = np.concatenate(sl_parts)
    order = np.argsort(t0, kind="stable")
    t0 = t0[order]
    sl = sl[order]

    # delta t0 (ns) of every selection
    selections = {}
    for superlayer in dt_cells.superlayers():
        selections[f"SL {superlayer}"] = np.diff(t0[sl == superlayer]) * timestamp_format.TU_NS
    selections["all SLs"] = np.diff(t0) * timestamp_format.TU_NS
    duration_s = (t0[-1] - t0[0]) * timestamp_format.TU_S if len(t0) > 1 else 0.0

    first = selections[f"SL {dt_cells.superlayers()[0]}"]
    max_us = args.max_us
    if max_us is None:
        max_us = 8 * np.mean(first) * 1e-3 if len(first) > 0 else 1000.0
    fit_max_us = max_us if args.fit_max_us is None else args.fit_max_us
    long_edges = np.linspace(0, max_us, args.long_bins + 1)
    short_edges = np.arange(0, args.short_range_ns + args.short_bin_ns, args.short_bin_ns)

    for name, delta_ns in selections.items():
        if len(delta_ns) == 0:
            log(f"[{label}] {name}: no fits")
            continue
        delta_us = delta_ns * 1e-3
        mean_rate_hz = (len(delta_ns) + 1) / duration_s if duration_s > 0 else np.nan
        long_counts, _ = np.histogram(delta_us, bins=long_edges)
        short_counts, _ = np.histogram(delta_ns, bins=short_edges)
        fit = fit_exponential(delta_us, args.fit_min_us, fit_max_us)
        if fit["ok"]:
            fit_centers, fit_expected, fit["chi2_ndf"] = expected_counts(fit, long_edges, long_counts, args.fit_min_us, fit_max_us)
        n_short = int(np.count_nonzero(delta_ns < args.fit_min_us * 1e3))

        text = f"{len(delta_ns) + 1:,} fits in {duration_s:.1f} s: mean rate {mean_rate_hz:.1f} Hz"
        if fit["ok"]:
            fit_rate_hz = 1e6 / fit["tau"]
            text += (f", exponential fit ({args.fit_min_us:g} - {fit_max_us:g} us, {fit['n']:,} values): tau = {fit['tau']:.1f} +- {fit['err_tau']:.1f} us, "
                     f"rate {fit_rate_hz:.1f} Hz, chi2/ndf {fit['chi2_ndf']:.2f}")
        else:
            text += ", exponential fit failed"
        log(f"[{label}] {name}: {text}; {n_short:,} delta t0 < {args.fit_min_us:g} us")

        fig, (ax_long, ax_short) = plt.subplots(2, 1, figsize=(12, 10), layout="constrained")
        draw_step(ax_long, long_edges, long_counts, "consecutive fits")
        if fit["ok"]:
            ax_long.plot(fit_centers, fit_expected, color="tab:red", linestyle="--", linewidth=1.2,
                         label=f"exponential fit: tau = {fit['tau']:.1f} +- {fit['err_tau']:.1f} us ({1e6 / fit['tau']:.1f} Hz), chi2/ndf {fit['chi2_ndf']:.2f}")
            ax_long.axvspan(args.fit_min_us, fit_max_us, color="0.93", zorder=0, label="fit range")
        ax_long.set_yscale("log")
        ax_long.set_xlabel("delta t0 of consecutive fits [us]")
        ax_long.set_ylabel(f"pairs / {long_edges[1] - long_edges[0]:.3g} us")
        ax_long.legend(fontsize=9)
        ax_long.set_title(f"long range (mean rate {mean_rate_hz:.1f} Hz)", fontsize=10)

        draw_step(ax_short, short_edges, short_counts, "consecutive fits")
        ax_short.set_yscale("log")
        ax_short.set_xlabel("delta t0 of consecutive fits [ns]")
        ax_short.set_ylabel(f"pairs / {args.short_bin_ns:g} ns")
        ax_short.set_title(f"short range: {n_short:,} pairs below the fit range ({args.fit_min_us:g} us)", fontsize=10)

        fig.suptitle(f"{file_name}: delta t0 of consecutive sl fits, {name}", fontsize=12)
        plot_utils.save_figure(fig, f"{file_name}_delta_t0_{plot_utils.safe_name(name)}", args, subdir=SUBDIR)

    plot_utils.show_figures(args)
    log(f"[{label}] DONE.")

if __name__ == "__main__":
    main()
