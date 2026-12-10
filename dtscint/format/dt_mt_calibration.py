###########################################
### ROOT FILE FORMAT: DT MEANTIMER CALIBRATION
###########################################
# One row per superlayer, pattern shape and meantimer formula (dt/meantimer.py MEANTIMER_FORMULAS): the peak of
# D = MT_A - MT_B fitted in the data (dt_sl_pattern-to-dt_mt_calibration.py). It is used instead of the nominal expected
# value of the formula (meantimer.peaks_from_calibration).

import numpy as np
from dtscint.format.definition import DTYPES

# root tree name
TREE = "dt_mt_calibration"

# column dtypes for this tree
SCHEMA = {
    # channel
    "sl": DTYPES["sl"],
    "pat_type": np.uint8,         # index of the shape in dt/sl_pattern.py SHAPES
    "formula": np.uint8,          # index of the formula in meantimer.MEANTIMER_FORMULAS[shape name]
    # peak of D
    "nominal_tu": np.float64,     # expected D from the cell size and the nominal drift velocity (TU)
    "peak_tu": np.float64,        # fitted peak position (TU)
    "sigma_tu": np.float64,       # fitted width (TU), nan if the fit failed
    "fit_ok": np.uint8,           # 1: fit done, 0: no entries or the fit failed -> the nominal value is used
    # statistics
    "n_patterns": np.int64,       # patterns of this superlayer and shape (every one is in the histogram of every formula)
    "n_in_fit": np.int64,         # entries of the histogram in the fit window
}
