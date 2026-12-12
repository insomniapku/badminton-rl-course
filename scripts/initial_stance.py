"""Mirror policy-specific initial root poses across the court."""

import math


def mirrored_stance(profile: dict, side: int) -> dict:
    """Validate canonical (negative-x half) ranges and rotate them by pi for side 1."""
    if side not in (0, 1):
        raise ValueError("Player side must be 0 or 1.")
    ranges = {}
    for axis, bounds in profile.items():
        if axis not in ("x", "y", "yaw") or len(bounds) != 2:
            raise ValueError(f"Unsupported stance field: {axis}")
        low, high = map(float, bounds)
        if not (math.isfinite(low) and math.isfinite(high) and low <= high):
            raise ValueError(f"Invalid {axis} range: {bounds}")
        if side == 1:
            low, high = (low + math.pi, high + math.pi) if axis == "yaw" else (-high, -low)
        ranges[axis] = (low, high)
    return ranges
