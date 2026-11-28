#!/usr/bin/env python3
"""Explicit binding for the experimental officialC++ V7 input generator."""
import ctypes
from pathlib import Path

import numpy as np


class NativeInputs:
    def __init__(self, library):
        self.library = ctypes.CDLL(str(library))
        self.function = self.library.chal2_inputs_v7
        self.function.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                 ctypes.c_void_p, ctypes.c_void_p]
        self.function.restype = ctypes.c_int
        self.library.chal2_inputs_error.restype = ctypes.c_char_p

    def positions(self, moves, target, handicap, turns):
        moves = np.ascontiguousarray(moves, dtype=np.uint16)
        turns = np.ascontiguousarray(turns, dtype=np.int32)
        count = len(turns)
        spatial = np.zeros((count, 22, 19, 19), np.float32)
        global_values = np.zeros((count, 19), np.float32)
        legal = np.zeros((count, 362), np.uint8)
        actions = np.zeros(count, np.int64)
        result = self.function(moves.ctypes.data, len(moves), int(target), int(handicap),
                               turns.ctypes.data, count, spatial.ctypes.data, global_values.ctypes.data,
                               legal.ctypes.data, actions.ctypes.data)
        if result != count:
            raise ValueError(self.library.chal2_inputs_error().decode())
        return spatial, global_values, actions, legal.astype(bool)
