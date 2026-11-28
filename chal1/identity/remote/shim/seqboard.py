"""Stand-in for seqboard.py on a machine without numba: returns the board codes precomputed by bcode_pre.py
(files bcode_<total moves>.npy in the directory named by BCODE_DIR)."""
import os
import numpy as np
def board_features(tokens, offsets):
    c = np.load(os.path.join(os.environ["BCODE_DIR"], f"bcode_{len(tokens)}.npy")); assert c.shape[1] == len(tokens)
    return c[0], None, c[1], None, np.zeros((len(offsets) - 1, 2), np.int64)
