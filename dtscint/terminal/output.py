########################################
### TERMINAL OUTPUT
########################################

import os
import re
import sys
import time

START_TIME = time.perf_counter()

### print a message with the time since the start of the script; flushed, so that it shows up immediately in batch logs
# colours (only in a terminal): time in cyan, the step name in square brackets at the start of the message in yellow,
# progress counters like "chunk 3 / 10" in magenta. DT_SCINT_COLOR=1 / 0 in the environment forces them on / off.
def log(message):
    message = str(message)
    prefix = f"[{time.perf_counter() - START_TIME:9.1f}s]"
    if use_color():
        prefix = "\033[36m" + prefix + "\033[0m"
        step = re.match(r"^(\s*)(\[[^\]]+\])", message)
        if step is not None:
            message = step.group(1) + "\033[33m" + step.group(2) + "\033[0m" + message[step.end():]
        for counter in set(re.findall(r"\b(?:chunk|block) [\d,]+ ?/ ?[\d,]+", message)):
            message = message.replace(counter, "\033[35m" + counter + "\033[0m")
    print(f"{prefix} {message}", flush=True)

def use_color():
    setting = os.environ.get("DT_SCINT_COLOR", "").strip().lower()
    if setting in ["1", "true", "yes", "on"]:
        return True
    if setting in ["0", "false", "no", "off"]:
        return False
    return sys.stdout.isatty()


