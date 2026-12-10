###########################################
### PLOTTING UTILS
###########################################
# Every plotting script uses the same arguments (add_plot_arguments):
#   --store_plots <directory>   store every figure as <directory>/<name>.<format>
#   --format png / pdf          file format of the stored figures
#   --show_plots                open the figures in windows at the end
#   --n_bins, --log_scale       defaults for the histograms
# Call setup_backend() before importing matplotlib.pyplot, so that no window system is needed when plots are only stored.

import os

from dtscint.terminal.output import log

# -----------------------------------------
# arguments
# -----------------------------------------

### the arguments of all plotting scripts
def add_plot_arguments(parser):
    parser.add_argument("--store_plots", type=str, default=None, help="directory to store the plots in")
    parser.add_argument("--format", type=str, default="png", choices=["png", "pdf"], help="file format of the stored plots")
    parser.add_argument("--show_plots", action="store_true", help="show the plots in windows")
    parser.add_argument("--n_bins", type=int, default=100, help="number of bins of the histograms (whole-number values: one bin per value)")
    parser.add_argument("--log_scale", action="store_true", help="logarithmic y axis of the histograms")

### stop with an error if the plots are neither stored nor shown
def check_plot_arguments(parser, args):
    if args.store_plots is None and not args.show_plots:
        parser.error("give --store_plots <directory> and/or --show_plots, otherwise the plots go nowhere")

# -----------------------------------------
# figure output and storage
# -----------------------------------------

### store a figure as <args.store_plots>/<name>.<args.format> and close it (unless the plots are shown)
# store in subdir of store_plots dir, if desired
def save_figure(fig, name, args, subdir=""):
    import matplotlib.pyplot as plt
    if args.store_plots is not None:
        out_dir = os.path.join(args.store_plots, subdir)
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{name}.{args.format}")
        fig.savefig(path, dpi=120)
        log(f"stored {path}")
    if not args.show_plots:
        plt.close(fig)

### show all open figures at the end of a script (only with --show_plots)
def show_figures(args):
    if args.show_plots:
        import matplotlib.pyplot as plt
        plt.show()

### choose the matplotlib backend: no window is needed unless plots are shown; call before importing matplotlib.pyplot
def setup_backend(show_plots):
    import matplotlib as mpl
    if not show_plots:
        mpl.use("Agg")

### a name which can be used in a file name (e.g. "chi2/ndf" -> "chi2_ndf")
def safe_name(name):
    for character in "/\\ :*?\"<>|":
        name = name.replace(character, "_")
    return name

