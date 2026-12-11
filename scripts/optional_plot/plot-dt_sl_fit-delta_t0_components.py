#################################################################
### short range of the time differences of consecutive superlayer fits: fit with several exponentials
# As plot-dt_sl_fit-delta_t0.py, but only delta t0 in --fit_min_ns ... --fit_max_ns (default the first 5 us), where the
# correlated fits are (fits of one muon in different superlayers, fits with secondary hits, ...). The histogram is fitted
#   dN/d(delta) = sum_k A_k exp(-delta / tau_k) + c
# with --n_components exponentials and a constant c (the uncorrelated pairs: the exponential of the muon rate, with tau of
# about a ms, is flat over a few us). Binned Poisson likelihood fit (dtscint/histogram/exponential_fit.py).
# The components are printed sorted by tau, with their number of pairs in the fit range.
# Plots (in <store_plots>/dt_sl_fit_delta_t0_components/), one per selection (SL 1, SL 2, SL 3, all SLs), three panels:
#   linear delta t0, log scale: data, sum of the fit, every component
#   the same with a logarithmic delta t0 axis (shows components of very different tau)
#   pulls (data - fit) / sqrt(fit): where the sum of exponentials does not describe the data
# All t0 and sl are read (16 bytes per fit), in chunks of --chunk_size rows.
#################################################################

import argparse
import os
import sys
import numpy as np

import dtscint.plot.utils as plot_utils
plot_utils.setup_backend(show_plots="--show_plots" in sys.argv)
import matplotlib.pyplot as plt

import dtscint.format.dt_sl_fit as sl_fit_format
import dtscint.format.timestamp as timestamp_format
import dtscint.geometry.dt_cells as dt_cells
import dtscint.histogram.exponential_fit as exponential_fit
import dtscint.rootfile.load as root_load
from dtscint.terminal.output import log

# ---------------------------------------------------------------

SUBDIR = "dt_sl_fit_delta_t0_components"
COMPONENT_COLORS = ["tab:orange", "tab:green", "tab:purple", "tab:brown", "tab:pink", "tab:olive", "tab:cyan"]

### step line of counts over edges into ax
def draw_step(ax, edges, counts, label, color=None, linestyle="-", linewidth=1.0):
    ax.step(edges, np.concatenate((counts, [counts[-1]])), where="post", color=color, linestyle=linestyle, linewidth=linewidth, label=label)

def main():
    parser = argparse.ArgumentParser(description="Short range of delta t0 of consecutive sl fits, fitted with several exponentials.")
    parser.add_argument("--fits_file", type=str, required=True, help="input file path: sl fits (.root), e.g. after the cuts")
    parser.add_argument("--n_components", type=int, default=3, help="number of exponentials (plus a constant)")
    parser.add_argument("--fit_min_ns", type=float, default=0, help="fit range: lower end (ns)")
    parser.add_argument("--fit_max_ns", type=float, default=5000, help="fit range: upper end (ns)")
    parser.add_argument("--bin_ns", type=float, default=2, help="bin width (ns)")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of fits read at once")
    plot_utils.add_plot_arguments(parser)
    args = parser.parse_args()
    plot_utils.check_plot_arguments(parser, args)

    label = "sl fit delta t0 components"
    root_load.check_input_file(args.fits_file)
    n_fits = root_load.number_of_rows(args.fits_file, sl_fit_format.TREE)
    file_name = os.path.splitext(os.path.basename(args.fits_file))[0]
    log(f"[{label}] START \"{args.fits_file}\" ({n_fits:,} fits), {args.n_components} exponentials + constant in "
        f"{args.fit_min_ns:g} - {args.fit_max_ns:g} ns, bins of {args.bin_ns:g} ns")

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

    selections = {}
    for superlayer in dt_cells.superlayers():
        selections[f"SL {superlayer}"] = np.diff(t0[sl == superlayer]) * timestamp_format.TU_NS
    selections["all SLs"] = np.diff(t0) * timestamp_format.TU_NS
    edges = np.arange(args.fit_min_ns, args.fit_max_ns + args.bin_ns / 2, args.bin_ns)

    for name, delta_ns in selections.items():
        counts, _ = np.histogram(delta_ns, bins=edges)
        if np.sum(counts) < 10 * (2 * args.n_components + 1):
            log(f"[{label}] {name}: too few pairs in the fit range ({int(np.sum(counts))})")
            continue
        fit = exponential_fit.fit_exponentials(edges, counts, args.n_components, with_constant=True)
        log(f"[{label}] {name}: {int(np.sum(counts)):,} pairs in the fit range, chi2/ndf {fit['chi2_ndf']:.2f}")
        for k in range(args.n_components):
            log(f"[{label}]   component {k + 1}: tau = {fit['tau'][k]:.2f} +- {fit['err_tau'][k]:.2f} ns, "
                f"{fit['n_pairs'][k]:,.0f} pairs ({100 * fit['n_pairs'][k] / np.sum(counts):.1f}%)")
        log(f"[{label}]   constant: {fit['constant'] * 1e3:.1f} pairs / us, {fit['n_constant']:,.0f} pairs "
            f"({100 * fit['n_constant'] / np.sum(counts):.1f}%)")

        total = np.sum(fit["expected"], axis=0)
        fig, (ax_linear, ax_log, ax_pull) = plt.subplots(3, 1, figsize=(12, 13), layout="constrained",
                                                         gridspec_kw={"height_ratios": [1, 1, 0.6]})
        for ax in (ax_linear, ax_log):
            draw_step(ax, edges, counts, "consecutive fits", color="tab:blue")
            draw_step(ax, edges, total, f"fit: {args.n_components} exponentials + constant, chi2/ndf {fit['chi2_ndf']:.2f}",
                      color="tab:red", linewidth=1.2)
            for k in range(args.n_components):
                draw_step(ax, edges, fit["expected"][k], f"tau = {fit['tau'][k]:.1f} +- {fit['err_tau'][k]:.1f} ns "
                          f"({fit['n_pairs'][k]:,.0f} pairs)", color=COMPONENT_COLORS[k % len(COMPONENT_COLORS)], linestyle="--")
            draw_step(ax, edges, fit["expected"][args.n_components], f"constant ({fit['constant'] * 1e3:.1f} pairs / us)",
                      color="0.5", linestyle=":")
            ax.set_yscale("log")
            ax.set_ylim(0.5, None)
            ax.set_ylabel(f"pairs / {args.bin_ns:g} ns")
        ax_linear.set_xlabel("delta t0 of consecutive fits [ns]")
        ax_linear.legend(fontsize=8)
        ax_log.set_xscale("log")
        ax_log.set_xlim(max(edges[0], args.bin_ns), edges[-1])
        ax_log.set_xlabel("delta t0 of consecutive fits [ns] (log scale)")
        pulls = np.where(total > 0, (counts - total) / np.sqrt(np.maximum(total, 1e-12)), 0.0)
        ax_pull.step(edges, np.concatenate((pulls, [pulls[-1]])), where="post", linewidth=0.8, color="tab:blue")
        ax_pull.axhline(0, color="0.5", linewidth=0.8)
        ax_pull.set_xscale("log")
        ax_pull.set_xlim(max(edges[0], args.bin_ns), edges[-1])
        ax_pull.set_xlabel("delta t0 of consecutive fits [ns] (log scale)")
        ax_pull.set_ylabel("(data - fit) / sqrt(fit)")
        fig.suptitle(f"{file_name}: delta t0 of consecutive sl fits, {name}", fontsize=12)
        plot_utils.save_figure(fig, f"{file_name}_delta_t0_components_{plot_utils.safe_name(name)}", args, subdir=SUBDIR)

    plot_utils.show_figures(args)
    log(f"[{label}] DONE.")

if __name__ == "__main__":
    main()
