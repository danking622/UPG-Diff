"""Scalar rank correlation without NumPy/BLAS/OpenMP initialization.

Equivalent to Pearson correlation of average ranks. A matrix multiplication is
unnecessary for this single pair of vectors and can initialize a second Intel
OpenMP runtime when MKL NumPy and PyTorch coexist in a Windows environment.
"""
from __future__ import annotations

import math


def finite_values(values):
    result = [float(v) for v in values]
    if not all(math.isfinite(v) for v in result):
        raise ValueError("Rank correlation requires finite values")
    return result


def rank_average(values):
    values = finite_values(values)
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + end - 1) / 2.0
        for position in order[start:end]:
            ranks[position] = rank
        start = end
    return ranks


def correlation(x, y):
    x, y = rank_average(x), rank_average(y)
    if len(x) != len(y):
        raise ValueError("Rank correlation vectors must have equal lengths")
    if len(x) < 2:
        return None
    mean_x = math.fsum(x) / len(x)
    mean_y = math.fsum(y) / len(y)
    dx = [v - mean_x for v in x]
    dy = [v - mean_y for v in y]
    xx = math.fsum(v*v for v in dx)
    yy = math.fsum(v*v for v in dy)
    if xx == 0.0 or yy == 0.0:
        return None
    xy = math.fsum(a*b for a, b in zip(dx, dy))
    return min(1.0, max(-1.0, xy / math.sqrt(xx * yy)))
