# Terrain repair result: indexed batch surface-height query

Written 2026-10-01 on branch `codex/belly-docking-curriculum` by claude-sonnet-5-5 (effort max) through `claude -p`.

No Git operation, no worktree, no delegation, no production learning/state/automation, `imgui.ini` and the config profile untouched, the production stop is intact. CPU only: no GPU, no simulator, no downloads. I wrote exactly two repository files plus this report; throwaway scripts lived in the system temp dir and are deleted.

Evidence levels: **measured** (CPU run, numbers below), **by construction** (argument written in the module comment), **UNVERIFIED** (nothing I ran covers it).

## 1. Result

The old `delivery_workflow.surface_height` scanned all global triangles once per goal (8192 times per world build). `loadshift_q.terrain_lookup.surface_heights` answers the whole goal batch from one index built per call, and returns exactly the numbers the old scalar query returned.

- Measured, **synthetic only**: 8192 goals over a synthetic 2,359,296-triangle mesh took 1.75 s (1.67 s on a second call) against 264 ms per goal for the old scan, **about 36 min extrapolated** from 6 sampled goals (the old scan was not run end to end). The 6 sampled results are identical to the old query.
- 36 CPU test cases pass in 1.1 s. Results are bit-identical to a verbatim copy of the old function on float32 and float64 meshes.
- The core worker has already wired it (section 5); nothing more is needed from me there.

## 2. Files

| File | State | What |
|---|---|---|
| `src/loadshift_q/terrain_lookup.py` | new, 89 lines, sha256 `1c2988bc5038…` | `surface_heights(vertices, faces, goals_xy, tile_size=(8., 8.)) -> float64 (E,)`; NumPy only, no module state |
| `tests/test_terrain_lookup.py` | new, 228 lines, sha256 `a8df15637752…` | 12 test functions, 36 cases |
| `runs/maintenance/20261001-continuous/repair-terrain-result.md` | new | this report |

Check: `vendor/IsaacLab/.venv/Scripts/python.exe -m pytest tests/test_terrain_lookup.py -q -p no:cacheprovider` -> **36 passed** (1.1 s). I did not run the whole `tests` tree: other workers' files change concurrently and their in-flight state is not my evidence.

## 3. Contract: same maths as the old query

Per goal, over every triangle with `|den| > 1e-10` (`den = (b_y-c_y)(a_x-c_x)+(c_x-b_x)(a_y-c_y)`, so vertical and degenerate faces are skipped): inside means `u >= -1e-5`, `v >= -1e-5`, `u+v <= 1.00001`; the height is `u*a_z+v*b_z+(1-u-v)*c_z`; the answer is the **max** over all containing triangles (overlapping landing box, tile floors and rocks all count); no containing triangle raises `ValueError`. The constants and the operation order are the old ones.

- **dtype**: a float32 mesh is evaluated in float32 exactly as the old function did (it received Python floats, which NumPy treats as weak scalars), goals are cast to that dtype; any other mesh dtype runs in float64. This is why equality with the old function is exact and not merely close.
- **Zeros and negatives**: results start at `-inf` with a separate found mask, so a height of exactly `0.0` or a negative floor is returned as is. Tested.
- **Outside**: `ValueError("Goal lies outside terrain mesh: N of E goals, first goals_xy[i]=(x, y)")`. The old prefix is kept; the message now names the first offender in the batch.
- **`tile_size`** only changes speed, never the result (tested at four sizes, including all-faces-global and a single bin).

Differences from the old function a caller can see (all fail closed):

1. Non-finite coordinates of a *referenced* vertex raise `ValueError`; the old code silently dropped such triangles. Unreferenced vertices are not checked.
2. Face indices that are negative or past the vertex count raise `ValueError`; the old code raised `IndexError` or wrapped negative indices.
3. Malformed shapes/dtypes, non-finite goals and a non-positive or non-pair `tile_size` raise `ValueError`.
4. An empty goal batch returns an empty array without building an index.

## 4. How it works

1. Triangles are filtered by the old `den` rule; bboxes are taken in float64.
2. **Normal** triangles (bbox no wider than `1.25` tiles on both axes) are binned once by centroid at tile size and sorted by bin. A goal scans only the 3x3 bins around it. By construction (comment at the top of the module): a point inside a triangle grown by the inclusive tolerance is within (2/3)(1+3e-5) of the bbox extent from the centroid on each axis, so the 3x3 neighbourhood finds every triangle up to 1.5 tiles wide; 1.25 leaves a rounding margin and keeps tile-sized floors with float noise in the index.
3. **Large** triangles (global floor, border faces, anything wider than `1.25` tiles) stay in a short list that every goal tests, so they are never lost.
4. Goal/triangle pairs are expanded and evaluated in chunks of about 65,536 pairs, so memory is bounded (one goal is never split, so a single enormous bin costs what the old per-goal scan cost). There is no E-by-M array and no per-goal Python loop; the Python loops are over the 9 neighbour offsets and over chunks.
5. Goals far outside the mesh are clipped before binning (no integer overflow, no aliasing onto a real bin) and simply find nothing.

## 5. Integration state (read-only look)

`scripts/delivery_workflow.py` already contains `EpisodeEnv.place_goals(vertices, faces)` which lazily imports `surface_heights` and calls it with float32 `vertices`, int32 `faces.reshape(-1,3)`, `self.env.goal[:,:2].cpu().numpy()` (float32) and `tile_size=(8.,8.)`. That matches this contract, and `(8., 8.)` equals the `TerrainGeneratorCfg(size=(8.,8.))` in the same file. `src/loadshift_q/terrain_lookup.py` is in its `CODE_FILES`, so the provenance hash picks up my file; I made no edit after the hash above. The old scalar `surface_height` is still in that file; my tests carry their own verbatim copy as the oracle, so deleting it there breaks nothing. I did not run `place_goals` (it needs the simulator).

This removes the goal-height scan from every world build. It does **not** remove the rebuild itself (review item L2: rough stages still rebuild the whole batch on almost every reset).

## 6. Evidence

### Tests (measured, CPU)

Every comparison is exact equality with the verbatim old function on every goal it accepts, and the batch must raise exactly when the old function raised for some goal.

| Requested scenario | Test |
|---|---|
| slope | plane `0.3x-0.2y+1` heightfield, float32 and float64, also checked against the analytic plane |
| tile floors, negative/non-origin/world grid | 5x4 tiles at origin (-20, -13), distinct heights some below zero; goals at centres, left edges, shared corners, mesh border; checked against an independent closed-square geometry oracle |
| overlapping landing patch | `landing_terrain` recipe: 1x1x.04 box at `ceiling+.025` over a rock, straddling two tiles; goals inside the patch must return the box top, goals just outside the floors/rock |
| vertical faces | walls collinear in x/y are ignored (floor value, exactly 0.0, returned); a walls-only mesh raises; the `1e-10` threshold itself (2e-10 counts, 5e-11 does not) |
| large global floor, border faces | 200 m floor plus two border strips plus rocks; negative floor `-0.75` survives; a mesh of only large faces |
| borders and tolerance | corners, edge midpoints, and points just inside/outside the 1e-5 tolerance across each of the three edges (`u`, `v`, `1-u-v`) |
| outside | batch raises naming the first offender; notch of an L-shaped mesh inside the bounding box; goals at +-1e9; empty batch |
| neighbour-bin reach | right triangles 1.0/1.25/1.3/1.9 tiles wide whose centroid sits at the very edge of its bin, goals near their far corners in all four orientations, square and 3x5 tiles |
| random overlapping meshes | 500 overlapping triangles plus two global-sized and two vertical faces; tile sizes (8,8), (3,5), (0.7,0.7), (50,50); float32/float32, float32 mesh with float64 goals, float64/float64 |
| chunking | results unchanged with the chunk size forced to 3 and 97 pairs |
| input validation | 16 malformed inputs raise `ValueError`; tile size far too small for the extent raises |
| 8192 tiles | synthetic 64x128 grid of 8 m tiles (floor + rock each, 14 triangles/tile, 114,688 faces, 32,768 goals incl. shared edges and corners) against analytic heights and 40 sampled goals against the old function; asserts every goal met at most its 3x3 neighbourhood (`<= 9*14` triangles) instead of all 114k, a count and not a timing |

No timing assertion exists anywhere in the tests.

### Do the tests catch a broken module? (throwaway, measured)

I ran the file against 8 degraded copies of the module kept in the temp dir (never the repo), each under `timeout 120`: no large-face fallback (16 failures), centre bin only (10), height 0 treated as missing (5), always-float64 evaluation (13), tolerance `-1e-3` (15), bin reach 4.0, no `1e-10` threshold, upper tolerance `1.0` instead of `1.00001`. The first two drafts of my tests missed the last variant (my "hypotenuse" goals exercised the `u` bound, not `u+v`) and caught the reach variant only through one random case; I added the third-edge goals and the far-corner test, and after that all 8 are caught (`sum_tolerance_dropped` by the borders test, `reach_too_generous` by the far-corner and one-bin tests). This was a one-off sensitivity check, not a suite in the repo.

### Performance: one synthetic batch (measured, synthetic only)

Mesh: 64x128 = 8192 tiles of 8 m, each a 12x12-cell rough heightfield (heights uniform in 0..0.2 m, 288 triangles per tile, vertices not shared between tiles): 1,384,448 vertices, 2,359,296 faces; float32 vertices, int32 faces, one random float32 goal per tile; `tile_size=(8., 8.)`. Windows, venv NumPy 2.5.1, single process.

| | Result |
|---|---|
| `surface_heights`, 8192 goals | 1.75 s first call, 1.67 s second call |
| pairs evaluated | 20,903,040 = 2,552 per goal (3x3 bins x 288 = 2,592 at most); all-pairs would be 19.3 billion |
| working set | 82 MB before the call, **753 MB peak** (about 285 bytes per triangle, transient) |
| old `surface_height`, per goal | 264 ms (mean of 6 sampled goals) -> **36.0 min extrapolated** for 8192 goals, not run end to end |
| agreement | the 6 sampled goals are identical to the old function; all 8192 goals found |

The chunk size is a tuning constant: 2^14..2^20 pairs measured 1.42..1.91 s on this batch, so I set 2^16. These numbers say nothing about the real terrain: I did not build it, and I do not know its triangles per tile. The cost model is pairs about 9 x (triangles per tile) x goals, and transient memory about 285 bytes per triangle.

## 7. Not done / UNVERIFIED

- No native or GPU run of `place_goals`; the real mesh size, its build time inside a world rebuild and its memory are unmeasured.
- Whether the USD mesh points and `env.goal` are in the same frame is the caller's assumption, unchanged from the old code and not re-verified here.
- Not added on purpose (optional architecture): per-bin bbox pruning (would cut the 9x neighbour overhead on tile-aligned meshes), any cache, per-world mesh mutation, dynamic physics.
- Nothing here changes training, rewards, observations, physics or assets, so there is no Trainlog entry from this change; the devlog for it is root's.
