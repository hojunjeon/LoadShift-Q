"""Stages and reproducible seeds for real-physics standing-balance experiments."""
import hashlib
import math
import random

# (height noise in metres, payload mode). Rough maps are generated afresh per trial.
STAGES = {
    "flat-empty": (0.0, "empty"),
    "flat-fixed": (0.0, "fixed"),
    "flat-sliding": (0.0, "sliding"),
    "rough-mild-fixed": (0.015, "fixed"),
    "rough-mild-sliding": (0.015, "sliding"),
    "rough-hard-fixed": (0.03, "fixed"),
    "rough-hard-sliding": (0.03, "sliding"),
}


def scenario(stage: str, trial: int, seed: int, split: str = "test") -> dict:
    if stage not in STAGES or trial < 0 or not 0 <= seed < 2**31 or split not in ("train", "test"):
        raise ValueError("invalid stage, trial, seed or split")
    digest = hashlib.sha256(f"{split}:{seed}:{stage}:{trial}".encode()).digest()
    terrain_seed = int.from_bytes(digest[:4], "little") % (2**31)
    payload_seed = int.from_bytes(digest[4:8], "little") % (2**31)
    rng = random.Random(payload_seed)
    height, mode = STAGES[stage]
    return dict(stage=stage, trial=trial, split=split, seed=seed, terrain_seed=terrain_seed,
                payload_seed=payload_seed, height_noise=height, payload_mode=mode,
                mass_ratio=0.0 if mode == "empty" else rng.uniform(0.05, 0.30),
                offset=0.0 if mode == "empty" else rng.uniform(-0.12, 0.12))


def support_margin(com_xy, support_xy) -> float | None:
    """Minimum signed distance to support-polygon edge lines; None below 3 supports."""
    points = sorted(set(tuple(p) for p in support_xy))
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    def half(seq):
        hull = []
        for point in seq:
            while len(hull) >= 2 and cross(hull[-2], hull[-1], point) <= 0:
                hull.pop()
            hull.append(point)
        return hull
    hull = half(points)[:-1] + half(reversed(points))[:-1]
    if len(hull) < 3:
        return None
    # Quasi-static diagnostic on the horizontal projection, not a dynamic stability guarantee.
    return min(cross(a, b, com_xy) / math.dist(a, b)
               for a, b in zip(hull, hull[1:] + hull[:1]))
