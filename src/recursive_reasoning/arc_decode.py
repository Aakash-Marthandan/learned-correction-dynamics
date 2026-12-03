"""NumPy implementation of the released ARC origin-anchored cropping convention.

Semantics follow alphaXiv/TRM's evaluation.arc._crop_np at revision
413f2f5c290e4091fda8efd73c7a2b3e329e1527: select the largest valid rectangle
anchored at (0, 0), break equal-area ties at the smallest height, then subtract
2 from color tokens. This vectorized implementation does not import model code.
"""
import numpy as np


def crop_tokens(tokens):
    grid = np.asarray(tokens).reshape(30, 30)
    valid = (grid >= 2) & (grid <= 11)
    widths = np.logical_and.accumulate(valid, axis=1).sum(axis=1)
    widths = np.minimum.accumulate(widths)
    areas = widths * np.arange(1, 31)
    row = int(areas.argmax())
    if not areas[row]:
        return np.empty((0, 0), dtype=np.uint8)
    return (grid[:row + 1, :int(widths[row])] - 2).astype(np.uint8)
