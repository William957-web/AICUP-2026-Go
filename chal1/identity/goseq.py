"""ctypes wrapper around goseq.c: per-move features for both colours of many games."""
import ctypes, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
FEAT = np.dtype([("loc", "<u2"), ("c8", "<u2"), ("misc", "<u2"), ("relopp", "<u2"), ("relown", "<u2"), ("idx", "<u2"), ("c12", "<u4"), ("ploc", "<u2"), ("pad", "<u2")])
_lib = None
def lib():
    global _lib
    if _lib is None:
        so = os.path.join(HERE, "libgoseq.so")
        if not os.path.exists(so):
            assert os.system(f"gcc -O2 -shared -fPIC -o {so} {os.path.join(HERE, 'goseq.c')}") == 0
        _lib = ctypes.CDLL(so)
        _lib.batch_features.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    return _lib
def features(moves, offs, maxm=160):
    """moves: uint16 array (bit 15 colour, low bits loc); offs: int64 [ngames+1]. Returns (black feats [n,maxm], white feats, nb, nw)."""
    n = len(offs) - 1; moves = np.ascontiguousarray(moves, dtype=np.uint16); offs = np.ascontiguousarray(offs, dtype=np.int64)
    fb = np.zeros((n, maxm), dtype=FEAT); fw = np.zeros((n, maxm), dtype=FEAT); nb = np.zeros(n, np.int32); nw = np.zeros(n, np.int32)
    lib().batch_features(moves.ctypes.data, offs.ctypes.data, n, fb.ctypes.data, fw.ctypes.data, maxm, nb.ctypes.data, nw.ctypes.data)
    return fb, fw, nb, nw
