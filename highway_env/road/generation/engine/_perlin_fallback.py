"""Dependency-free fallback for the optional ``noise`` package.

Only ``pnoise2`` is used by the road-generation engine.  This module provides a
classic 2D Perlin implementation with the same call signature so that importing
``highway_env`` does not require a C compiler when the optional dependency is
missing.  The procedural road generator is not used by the risk-adaptive
experiments, but keeping the function avoids degrading the upstream feature.
"""

from __future__ import annotations

import math
import random

_permutation = list(range(256))
random.Random(0).shuffle(_permutation)
_P = _permutation * 2


def _fade(t: float) -> float:
    return t * t * t * (t * (t * 6 - 15) + 10)


def _lerp(a: float, b: float, t: float) -> float:
    return a + t * (b - a)


def _grad(h: int, x: float, y: float) -> float:
    h &= 3
    u = x if h < 2 else -x
    v = y if h & 1 == 0 else -y
    return u + v


def _noise2(x: float, y: float) -> float:
    xi = math.floor(x)
    yi = math.floor(y)
    xf = x - xi
    yf = y - yi
    X = int(xi) & 255
    Y = int(yi) & 255
    u = _fade(xf)
    v = _fade(yf)
    aa = _P[_P[X] + Y]
    ab = _P[_P[X] + Y + 1]
    ba = _P[_P[X + 1] + Y]
    bb = _P[_P[X + 1] + Y + 1]
    x1 = _lerp(_grad(aa, xf, yf), _grad(ba, xf - 1, yf), u)
    x2 = _lerp(_grad(ab, xf, yf - 1), _grad(bb, xf - 1, yf - 1), u)
    return 2.0 * _lerp(x1, x2, v)


def pnoise2(
    x: float,
    y: float,
    octaves: int = 1,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    repeatx: int = 1024,
    repeaty: int = 1024,
    base: int = 0,
) -> float:
    total = 0.0
    frequency = 1.0
    amplitude = 1.0
    max_amplitude = 0.0
    for _ in range(max(1, int(octaves))):
        total += _noise2(x * frequency + base, y * frequency + base) * amplitude
        max_amplitude += amplitude
        amplitude *= persistence
        frequency *= lacunarity
    return total / max_amplitude if max_amplitude else 0.0
