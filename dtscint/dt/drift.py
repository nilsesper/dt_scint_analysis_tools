###########################################
### DRIFT IN THE DT CELLS: drift velocity and maximum drift time
###########################################
# Used by the pattern search (time window of the 4 hits of a pattern), the meantimer and the track fits.

import dtscint.format.timestamp as timestamp_format

# drift velocity (um/ns): nominal value, and the range allowed when it is a fit parameter
DRIFT_VELOCITY_UM_PER_NS = 54.5
DRIFT_VELOCITY_MIN_UM_PER_NS = 48
DRIFT_VELOCITY_MAX_UM_PER_NS = 62

# lowest drift velocity for the time window of the pattern search (um/ns): below the fit range, to be sure
DRIFT_VELOCITY_PATTERN_WINDOW_UM_PER_NS = 45

# largest drift distance: half the cell width (mm)
MAX_DRIFT_DISTANCE_MM = 42 / 2

# largest drift time (TU): half a cell at the drift velocity of the pattern window (21 mm / 45 um/ns = 466.7 ns = 597.3 TU)
MAX_DRIFT_TIME_TU = (MAX_DRIFT_DISTANCE_MM * 1e3 / DRIFT_VELOCITY_PATTERN_WINDOW_UM_PER_NS) / timestamp_format.TU_NS
