###########################################
### ROOT FILES: general utils
###########################################

import os
import numpy as np
import uproot

# -----------------------------------------
# general utils
# -----------------------------------------

### number of rows of a table
def number_of_rows_of(data):
    if len(data) == 0:
        return 0
    first_branch = list(data.keys())[0]
    return len(data[first_branch])
