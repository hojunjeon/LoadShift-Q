# Box visual (glass + mount), minimal result
Changed: `scripts/build_asset.py` (BOX_ASSET_VERSION 2 -> 3, visual-only mount), `src/loadshift_q/glass_visual.py` (new), `tests/test_box_visual.py` (new).
Mount: dark `baseplate` under the floor plus 4 `standoff_*` sunk into the robot's top shell (z .06 to .222), plain USD cubes under /Robot/box. No collision, mass or body; the 5 tray colliders, friction .12/.08, 1 kg box, fixed joint and belly pad are untouched (asserted on the USD).
The generated asset was not rebuilt (production untouched): `ensure_box` in `setup()` rebuilds it at the next start (stale: 2 != 3). It adds 5 visual shapes per env, loaded only with GUI or recording.
Interface: `from loadshift_q.glass_visual import attach_glass`, then `attach_glass(viewer, env)` once the viewer's model is bound (first viewer and the reuse path after `set_model`). Idempotent, rebinds env, returns None when the viewer has no `.renderer`.
How: wraps this renderer's `_render_scene` (its only caller is `RendererGL.render`), so the glass lands after the opaque pass in the same frame buffer that the window and `get_frame()` (MP4) read.
Draw: 4 alpha quads on the tray walls (robot frame x +-.24, y +-.17, z .25..45) at the root pose of `env.gui_env_index` (read per frame, xyzw); GLSL 330 through pyglet; alpha `ALPHA`=.20 plus Fresnel, sun glint and rims; depth test on, depth write off, two-sided; GL state saved and restored.
Failure: any exception or GL error disables the glass ("Tray glass disabled" in the log), never the frame; `attach_glass` re-arms it. Tune opacity with `glass_visual.ALPHA`.
Limits: assumes zero world offsets (Isaac Lab `world_spacing` default, set nowhere in this repo) and a Z-up root frame; no refraction (RTX only); USD opacity is not authored because GL ignores it.
Check: `pytest tests/test_box_visual.py` = 4 passed in 0.34 s on CPU (USD mount, binding and version; quad and pose maths; attach wiring; fake-GL draw with state restore).
Not done: no real GL context was created, so shader compile and pixels stay unverified until Root's native frame check; no GPU, git or full suite.
