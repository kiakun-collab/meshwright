# SPDX-License-Identifier: Apache-2.0
"""Evaluate glTF animation samplers at an arbitrary time."""

import math

import numpy as np


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def sample(track, time, default=None, rotation=False):
    """Sample ``(times, values, interpolation)`` at ``time`` seconds.

    ``values`` has one row per key (three rows per key for CUBICSPLINE:
    in-tangent, value, out-tangent). Rotations are slerped as xyzw quaternions.
    Times outside the track clamp to the first or last key.
    """
    if track is None:
        return default
    times, values, interpolation = track
    if interpolation == "CUBICSPLINE":
        tangents_in, keys, tangents_out = values.reshape(len(times), 3, -1).transpose(1, 0, 2)
    else:
        keys = values
    if time <= times[0]:
        return keys[0]
    if time >= times[-1]:
        return keys[-1]
    right = int(np.searchsorted(times, time, side="right"))
    left = right - 1
    a, b = keys[left], keys[right]
    if interpolation == "STEP":
        return a
    dt = float(times[right] - times[left])
    u = float(time - times[left]) / dt
    if interpolation == "CUBICSPLINE":
        return ((2*u**3 - 3*u**2 + 1)*a + (u**3 - 2*u**2 + u)*dt*tangents_out[left]
                + (-2*u**3 + 3*u**2)*b + (u**3 - u**2)*dt*tangents_in[right])
    if not rotation:
        return (1. - u) * a + u * b
    dot = float(a @ b)
    if dot < 0.:
        b, dot = -b, -dot
    if dot > 0.9995:
        return _unit((1. - u) * a + u * b)
    theta = math.acos(dot)
    return (math.sin((1. - u) * theta) * a + math.sin(u * theta) * b) / math.sin(theta)
