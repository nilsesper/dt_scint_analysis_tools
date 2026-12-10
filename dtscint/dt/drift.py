###########################################
### DRIFT IN THE DT CELLS: drift velocity and maximum drift time
###########################################
# Used by the pattern search (time window of the 4 hits of a pattern) and the track fits.

import dtscint.format.timestamp as timestamp_format

# drift velocity (um/ns): nominal value, and the bounds when it is a fit parameter
DRIFT_VELOCITY_UM_PER_NS = 54.5
DRIFT_VELOCITY_MIN_UM_PER_NS = 20
DRIFT_VELOCITY_MAX_UM_PER_NS = 100

# largest drift distance: half the cell width (mm)
MAX_DRIFT_DISTANCE_MM = 42 / 2

# largest drift time (TU)
#   nominal drift velocity: 600 ns (21 mm / 54.5 um/ns = 385 ns, with a margin)
#   free drift velocity:    21 mm at the lowest drift velocity of the fit (20 um/ns -> 1050 ns)
MAX_DRIFT_TIME_TU = 600 / timestamp_format.TU_NS
MAX_DRIFT_TIME_VD_MIN_TU = (MAX_DRIFT_DISTANCE_MM * 1e3 / DRIFT_VELOCITY_MIN_UM_PER_NS) / timestamp_format.TU_NS

# tolerance of t0 beyond the largest drift time (TU)
T0_TOLERANCE_TU = 0
