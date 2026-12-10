###########################################
### DUMPFILE: raw data words of the HTG box, read block by block
###########################################
# A dumpfile is a text file with one 64 bit data word per line, written as a decimal number.
# It can be much larger than the memory, so it is never read at once: read_blocks() gives the data words in blocks
# of at most block_lines lines, one block after the other. Only one block is in memory at a time.
#
#     timestamps = dumpfile.TimestampBuilder()
#     for words, first_idx, fraction_done in dumpfile.read_blocks("run.txt", block_lines=1_000_000, n_lines_to_skip=50_000):
#         hits = dumpfile.hits_of_block(words, first_idx, timestamps)   # {"tdc", "bx", "oc", "ts", "ro_ch", "ch", "idx"}
#
# Timestamps: the orbit counter of the data words starts again at 0 after ORBIT_COUNTER_RANGE orbits. To get a
# timestamp that keeps growing, the overflows are counted from the start of the file. A TimestampBuilder remembers
# the count from one block to the next, so the blocks must be given to it in the order of the file:
#
#     timestamps = dumpfile.TimestampBuilder()
#     for words, fraction_done in dumpfile.read_blocks(...):
#         fields = dumpfile.decode_words(words)
#         ts = timestamps.add(fields)                  # int64 timestamps in TU (1 TU = 1 TDC count)
#
# Memory: a block of 1,000,000 lines needs about 8 MB for the words and ~20 MB for the decoded fields.

import itertools
import os
import numpy as np

from dtscint.format.dumpfile_hit import FIELDS, SCHEMA, TDC_PER_BX, BX_PER_ORBIT, ORBIT_COUNTER_RANGE, OC_JUMP_FOR_OVERFLOW

# -----------------------------------------
# reading
# -----------------------------------------

### the data words of a dumpfile in blocks of at most block_lines lines (generator)
# yields (words, first_idx, fraction_done):
#   words:         uint64 numpy array
#   first_idx:     number of the first word of the block in the dumpfile, counted from 0 at the first data word
#                  of the file; skipped words are counted as well, so a hit keeps its idx however many lines are skipped
#   fraction_done: part of the file read so far (0 ... 1)
# n_lines_to_skip: lines at the start of the file which are ignored (e.g. old hits still in the readout buffer)
# empty lines are ignored (they are not data words and are not counted)
def read_blocks(path, block_lines, n_lines_to_skip=0):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Dumpfile not found: {path}")
    if block_lines < 1:
        raise ValueError(f"block_lines must be at least 1, got {block_lines}")
    file_size = os.path.getsize(path)
    next_idx = 0  # number of the next data word in the file
    with open(path, "rb") as f:
        for _ in range(n_lines_to_skip):
            line = f.readline()
            if line == b"":
                break
            if line.strip() != b"":
                next_idx += 1  # a skipped data word still gets its number
        while True:
            lines = list(itertools.islice(f, block_lines))  # the next block_lines lines (fewer at the end of the file)
            if len(lines) == 0:
                break
            words = words_from_lines(lines)
            first_idx = next_idx
            next_idx += len(words)
            fraction_done = f.tell() / file_size if file_size > 0 else 1.0
            yield words, first_idx, fraction_done

### text lines with one decimal number each -> uint64 array (empty lines are left out)
# a line which is not a number from 0 to 2^64 - 1 stops with an error
def words_from_lines(lines):
    numbers = []
    for line in lines:
        line = line.strip()
        if line == b"":
            continue
        numbers.append(int(line))
    return np.array(numbers, dtype=np.uint64)

### the fields of data words: {name: numpy array}
def decode_words(words, fields=FIELDS, schema=SCHEMA):
    words = np.asarray(words, dtype=np.uint64)
    decoded = {}
    for name in fields:
        lowest_bit, n_bits = fields[name]
        dtype = schema[name]
        mask = np.uint64((1 << n_bits) - 1)
        decoded[name] = ((words >> np.uint64(lowest_bit)) & mask).astype(dtype)
    return decoded

### the dumpfile hits of one block: decoded fields, timestamp and idx, as {branch: numpy array} with the branches of SCHEMA
# timestamps: the TimestampBuilder of the file (the blocks have to come in the order of the file)
def hits_of_block(words, first_idx, timestamps):
    hits = decode_words(words)
    hits["ts"] = timestamps.add(hits)
    hits["idx"] = np.arange(first_idx, first_idx + len(words), dtype=SCHEMA["idx"])
    ordered = {}
    for branch in SCHEMA:
        ordered[branch] = hits[branch]
    return ordered

### number of lines of a file (read in pieces of 16 MB, for progress output or checks; not needed for read_blocks)
def count_lines(path):
    n_lines = 0
    last_byte = b""
    with open(path, "rb") as f:
        while True:
            buffer = f.read(16 * 1024 * 1024)
            if len(buffer) == 0:
                break
            n_lines += buffer.count(b"\n")
            last_byte = buffer[-1:]
    if last_byte != b"" and last_byte != b"\n":
        n_lines += 1  # last line without line break
    return n_lines

# -----------------------------------------
# timestamps
# -----------------------------------------

### timestamps of the data words, block by block, counting the orbit counter overflows from the start of the file
class TimestampBuilder:

    def __init__(self, orbit_counter_range=ORBIT_COUNTER_RANGE, oc_jump_for_overflow=OC_JUMP_FOR_OVERFLOW, ts_dtype=SCHEMA["ts"]):
        self.orbit_counter_range = orbit_counter_range
        self.oc_jump_for_overflow = oc_jump_for_overflow
        self.n_overflows = 0  # overflows found so far
        self.last_oc = None   # orbit counter of the last data word of the previous block
        self.ts_dtype = ts_dtype # dtype of generated ts

    ### timestamps (int64, TU) of the decoded data words of the next block
    # An overflow is a jump back of the orbit counter by more than oc_jump_for_overflow from one data word to the next;
    # every word after the jump gets one more overflow.
    def add(self, fields):
        oc = fields["oc"].astype(np.int64)
        if len(oc) == 0:
            return np.zeros(0, dtype=np.int64)
        if np.amax(oc) >= self.orbit_counter_range:
            raise ValueError(f"Orbit counter {np.amax(oc):,} found, but the orbit counter range is {self.orbit_counter_range:,}: "
                             f"set orbit_counter_range to the range of the setup")
        if self.last_oc is None:
            self.last_oc = oc[0]
        previous_oc = np.concatenate(([self.last_oc], oc[:-1]))  # orbit counter of the word before each word
        is_overflow = (previous_oc - oc) > self.oc_jump_for_overflow
        n_overflows = self.n_overflows + np.cumsum(is_overflow)    # overflows before (and at) each word
        self.n_overflows = int(n_overflows[-1])
        self.last_oc = oc[-1]
        orbit = oc + self.orbit_counter_range * n_overflows
        bx = fields["bx"].astype(np.int64)
        tdc = fields["tdc"].astype(np.int64)
        ts = tdc + TDC_PER_BX * (bx + BX_PER_ORBIT * orbit)
        ts = ts.astype(self.ts_dtype)
        return ts


