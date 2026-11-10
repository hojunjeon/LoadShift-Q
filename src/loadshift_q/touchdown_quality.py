"""Where a landed foot stands: a per-cell badness grid of the ground-truth terrain for the touchdown outcome reward (stepping-v3, 2026-11-10).

User (2026-11-10): overcome rough ground like a climber: perceive, decide which foot goes where, then place it. Not flailing until a run
gets lucky. The planned-foothold reward (2026-10-28 .. 2026-11-10) paid a foot for landing near a planner target that ignored the gait
phase and the foot's own position; in 12 days 0.6-3.3 % of the touchdowns landed within 5 cm and the policy never followed it (trainlog
142). Here the reward judges the outcome of each placement on the real ground instead: did the foot land on an edge, or in a hole?

badness 0..1 per cell = max(edge, hole):
- edge: the height spread within EDGE_RADIUS_M of the foot beyond what an even slope explains (foothold_plan.steppability's edge rule),
  soft from EDGE_OK_M to EDGE_BAD_M. A foot on a rim slips off or loads a corner.
- hole: how far the cell lies below the morphological closing of the ground over a HOLE_WINDOW_M square, soft from HOLE_OK_M to HOLE_BAD_M.
  The closing fills every concavity narrower than the window (a gap between stones, a crevice, a stride gap) and leaves steps and slopes
  alone, so a foot at the foot of a ledge is fine and a foot in a gap is not.
The slope itself is not judged: stage-8 ground is 32 deg everywhere and no placement avoids it.

Pure numpy/scipy on the 0.05 m height grid (height_map.build_height_grid); the env uploads it as uint8 (0..255) and looks feet up nearest.
"""
import math
import numpy as np
from scipy import ndimage

VERSION = 'touchdown-quality-v1'
# the square around the foot whose spread is judged: a half side of 0.05 m (the ANYmal C foot is about 0.03 m in radius). First 0.08 m
# (foothold_plan.EDGE_RADIUS_M, a 0.25 m square at the 0.05 m grid): CPU check 2026-11-10, half of every stone-v3 top (0.05 m in from
# its rim) read as an edge and only 15-30 % of a band was a hold.
EDGE_RADIUS_M = .05
SLOPE_BASE_M = .30               # half base of the gradient that is taken as the even slope under the foot
EDGE_OK_M, EDGE_BAD_M = .04, .12  # foothold_plan's soft edge band (EDGE_DROP_M x 0.5 .. x 1.5)
HOLE_WINDOW_M = .65              # fills gaps up to about 0.6 m: stone gaps (at most 0.40 m) and the v12 stride gaps (0.25-0.40 m) with margin
# a cell 0.30 m below its filled surface swallows the lower leg (the stones-v3 pit is 0.35 m); a shallow hollow holds a foot. First
# 0.10-0.25 m: CPU check 2026-11-10, 9-12 % of plain stage-8 ground read as holes; at 0.15-0.30 m stage-8 tiles are 12-15 % bad in all
# (rims 6-7 %) and the stone gaps stay 86-90 % bad.
HOLE_OK_M, HOLE_BAD_M = .15, .30


def _soft_bad(value, ok, bad):
    """0 at or below ok, 1 at or above bad, linear between."""
    return np.clip((value-ok)/(bad-ok), 0., 1.)


def badness(heights, resolution):
    """Per-cell badness 0..1 (float32) of a height grid heights[i, j] [m] at `resolution` [m]."""
    h = np.asarray(heights, np.float32);res = float(resolution)
    r = max(1, int(round(EDGE_RADIUS_M/res)));size = 2*r+1
    drop = ndimage.maximum_filter(h, size=size, mode='nearest')-ndimage.minimum_filter(h, size=size, mode='nearest')
    # the even-slope share of the spread across the square, from the gradient over the wider SLOPE_BASE_M: an even slope has the same gradient
    # at every scale and cancels; a rim spreads its drop over the wide base, so most of it stays an edge (a gradient over the edge square
    # itself read every step as a steep slope and cancelled it: unit test 2026-11-10)
    k = max(r+1, int(round(SLOPE_BASE_M/res)))
    gx = (ndimage.shift(h, (-k, 0), order=0, mode='nearest')-ndimage.shift(h, (k, 0), order=0, mode='nearest'))/(2*k*res)
    gy = (ndimage.shift(h, (0, -k), order=0, mode='nearest')-ndimage.shift(h, (0, k), order=0, mode='nearest'))/(2*k*res)
    edge = np.maximum(drop-(np.abs(gx)+np.abs(gy))*r*res*2, 0.)
    w = 2*max(1, int(round(HOLE_WINDOW_M/res/2)))+1
    hole = ndimage.grey_closing(h, size=(w, w), mode='nearest')-h
    return np.maximum(_soft_bad(edge, EDGE_OK_M, EDGE_BAD_M), _soft_bad(hole, HOLE_OK_M, HOLE_BAD_M)).astype(np.float32)


def badness_u8(heights, resolution):
    """badness() as uint8 0..255 (the env's GPU copy: a quarter of the float grid)."""
    return np.rint(badness(heights, resolution)*255.).astype(np.uint8)
