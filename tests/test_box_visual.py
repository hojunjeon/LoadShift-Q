"""CPU checks for the tray's visual layer: the USD mount leaves the physics binding alone, and the GL glass helper's maths and GL calls."""
import ctypes
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from loadshift_q import glass_visual as glass

ROOT = Path(__file__).resolve().parents[1]
SOURCE = next((ROOT / "vendor/assets").rglob("anymal_c.usd"), None)
builder = runpy.run_path(str(ROOT / "scripts/build_asset.py"))


@pytest.mark.skipif(SOURCE is None, reason="local ANYmal-C USD is not downloaded")
def test_mount_is_visual_only_walls_match_the_glass_and_the_old_asset_is_stale(tmp_path):
    from pxr import Usd, UsdGeom, UsdPhysics
    asset = tmp_path / "anymal_c_box.usda"
    builder["build_box"](SOURCE.resolve(), asset)
    assert builder["box_asset_stale"](asset, SOURCE.resolve()) is None  # version, bound tray friction (.12/.08) and source reference
    stage = Usd.Stage.Open(str(asset))
    box = stage.GetPrimAtPath("/Robot/box")
    walk = lambda api: [p.GetName() for p in Usd.PrimRange(box) if p.HasAPI(api)]
    # physics: the five tray colliders only, one 1 kg body fixed to base, the pad collider and its pose untouched
    assert sorted(walk(UsdPhysics.CollisionAPI)) == ["floor", "front", "left", "rear", "right"]
    assert walk(UsdPhysics.RigidBodyAPI) == ["box"] and walk(UsdPhysics.MassAPI) == ["box"]
    assert UsdPhysics.MassAPI(box).GetMassAttr().Get() == 1.
    joint = UsdPhysics.FixedJoint(stage.GetPrimAtPath("/Robot/box_attach"))
    assert [str(t) for t in joint.GetBody0Rel().GetTargets()] == ["/Robot/base"]
    assert [str(t) for t in joint.GetBody1Rel().GetTargets()] == ["/Robot/box"]
    pad = stage.GetPrimAtPath("/Robot/base/belly_pad")
    assert pad.HasAPI(UsdPhysics.CollisionAPI) and tuple(pad.GetAttribute("xformOp:translate").Get()) == pytest.approx((0, 0, -.105))
    assert tuple(pad.GetAttribute("xformOp:scale").Get()) == pytest.approx((.30, .18, .02))

    def corners(name):
        prim = box.GetChild(name)
        assert prim.IsA(UsdGeom.Cube) and prim.GetAttribute("size").Get() == 1.
        centre, size = (np.array(prim.GetAttribute(f"xformOp:{op}").Get(), float) for op in ("translate", "scale"))
        return centre - size/2, centre + size/2

    # the glass quads sit on the collision walls (centre planes, z span) that the USD keeps invisible as guide prims
    for name, axis, plane in (("front", 0, glass.HALF_X), ("rear", 0, -glass.HALF_X), ("left", 1, glass.HALF_Y), ("right", 1, -glass.HALF_Y)):
        low, high = corners(name)
        assert (low[axis] + high[axis])/2 == pytest.approx(plane, abs=1e-6)
        assert (low[2], high[2]) == pytest.approx((glass.Z_LOW, glass.Z_HIGH), abs=1e-6)
        assert UsdGeom.Imageable(box.GetChild(name)).GetPurposeAttr().Get() == UsdGeom.Tokens.guide
    floor_low, floor_high = corners("floor")
    assert UsdGeom.Imageable(box.GetChild("floor")).GetPurposeAttr().Get() != UsdGeom.Tokens.guide
    assert floor_high[2] == pytest.approx(glass.Z_LOW, abs=1e-6)

    # mount: a plate hung under the floor, standoffs from inside the robot's top shell up into the plate
    plate_low, plate_high = corners("baseplate")
    assert plate_low[2] < floor_low[2] <= plate_high[2] and (plate_low[:2] >= floor_low[:2]).all() and (plate_high[:2] <= floor_high[:2]).all()
    shell = stage.GetPrimAtPath("/Robot/base/visuals/mesh_20")  # the ANYmal top shell
    to_world = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(shell))
    points = np.array(UsdGeom.Mesh(shell).GetPointsAttr().Get(), float)
    points = (np.c_[points, np.ones(len(points))] @ to_world)[:, :3]
    standoffs = [p.GetName() for p in box.GetChildren() if p.GetName().startswith("standoff_")]
    assert len(standoffs) == 4
    for name in standoffs:
        low, high = corners(name)
        under = points[(abs(points[:, 0] - (low[0] + high[0])/2) < .03) & (abs(points[:, 1] - (low[1] + high[1])/2) < .03)]
        assert low[2] + .005 < under[:, 2].max() < plate_low[2]  # the foot is sunk into the shell, the shell is far below the plate
        assert plate_low[2] < high[2] <= plate_high[2] and (low[:2] >= plate_low[:2]).all() and (high[:2] <= plate_high[:2]).all()
    assert not any(UsdGeom.Imageable(box.GetChild(n)).GetPurposeAttr().Get() == UsdGeom.Tokens.guide for n in standoffs + ["baseplate"])

    stage.GetDefaultPrim().SetCustomDataByKey("loadshift:boxAssetVersion", 2)  # the friction-only asset has no mount
    stage.GetRootLayer().Save()
    assert "version" in builder["box_asset_stale"](asset, SOURCE.resolve())


def test_panels_stand_on_the_tray_walls_and_the_pose_follows_the_selected_world():
    rows = glass._panels()
    xyz, normal, edge = rows[:, :3], rows[:, 3:6], rows[:, 6:]
    assert rows.shape == (24, 10) and rows.dtype == np.float32
    assert (np.isclose(abs(xyz[:, 0]), glass.HALF_X) | np.isclose(abs(xyz[:, 1]), glass.HALF_Y)).all()
    assert np.allclose([xyz[:, 0].max(), xyz[:, 1].max(), xyz[:, 2].min(), xyz[:, 2].max()],
                       [glass.HALF_X, glass.HALF_Y, glass.Z_LOW, glass.Z_HIGH])
    assert (np.einsum("ij,ij->i", xyz[:, :2], normal[:, :2]) > 0).all()  # normals point out of the tray
    assert np.allclose(edge[:, 2] + edge[:, 3], glass.Z_HIGH - glass.Z_LOW)
    assert np.allclose(edge[:, 0] + edge[:, 1], np.where(normal[:, 0] != 0, 2*glass.HALF_Y, 2*glass.HALF_X))

    turn = (0, 0, np.sin(np.pi/4), np.cos(np.pi/4))  # +90 degrees about z, (x, y, z, w): the robot's +x becomes world +y
    front = glass._root_to_world([10., 20., .5], turn) @ [glass.HALF_X, 0, glass.Z_LOW, 1]
    assert front[:3] == pytest.approx([10., 20. + glass.HALF_X, .5 + glass.Z_LOW])

    data = SimpleNamespace(root_link_pos_w=SimpleNamespace(torch=np.array([[0., 0, 0], [5., 6, .5], [9., 9, 9]], np.float32)),
                           root_link_quat_w=SimpleNamespace(torch=np.array([[0., 0, 0, 1]]*3, np.float32)))  # .torch: a tensor in the real env
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, gui_env_index=1)
    shown = glass._Glass(None)
    shown.env = env
    assert shown.pose() == ([5., 6., .5], [0., 0., 0., 1.])
    env.gui_env_index = 2
    assert shown.pose()[0] == [9., 9., 9.]


def test_attach_wraps_the_opaque_pass_once_and_rebinds_the_env(monkeypatch):
    calls = []
    renderer = SimpleNamespace(_render_scene=lambda objects: calls.append(("opaque", objects)))
    viewer, first, second = SimpleNamespace(renderer=renderer), object(), object()
    monkeypatch.setattr(glass._Glass, "draw", lambda self: calls.append(("glass", self.env)))
    shown = glass.attach_glass(viewer, first)
    wrapper = renderer._render_scene
    assert glass.attach_glass(viewer, second) is shown and renderer._render_scene is wrapper  # idempotent, same wrapper
    renderer._render_scene("scene")
    assert calls == [("opaque", "scene"), ("glass", second)]  # after the opaque pass, once, on the current env
    shown.failed = True
    assert glass.attach_glass(viewer, first) is shown and not shown.failed  # a rebind re-arms a failed glass
    assert glass.attach_glass(SimpleNamespace(), first) is None  # no GL renderer: nothing to do


class FakeGL:
    """The GL state the glass touches, tracked in a dict; every other call is accepted and ignored."""
    GL_BLEND, GL_CULL_FACE, GL_DEPTH_TEST, GL_CURRENT_PROGRAM, GL_DEPTH_WRITEMASK = "blend", "cull", "depth", "program", "mask"
    GL_BLEND_SRC_RGB, GL_BLEND_DST_RGB, GL_BLEND_SRC_ALPHA, GL_BLEND_DST_ALPHA = "src_rgb", "dst_rgb", "src_a", "dst_a"
    GL_FALSE, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA = 0, 770, 771
    GLint, GLboolean, GLuint = ctypes.c_int, ctypes.c_ubyte, ctypes.c_uint

    def __init__(self):
        self.state = dict(blend=0, cull=1, depth=1, program=7, mask=1, src_rgb=1, dst_rgb=0, src_a=1, dst_a=0)
        self.drawn, self.error = [], 0

    def glIsEnabled(self, cap): return self.state[cap]
    def glEnable(self, cap): self.state[cap] = 1
    def glDisable(self, cap): self.state[cap] = 0
    def glDepthMask(self, flag): self.state["mask"] = int(flag)
    def glUseProgram(self, program): self.state["program"] = program
    def glGetIntegerv(self, query, out): out.value = self.state[query]
    glGetBooleanv = glGetIntegerv
    def glBlendFunc(self, src, dst): self.glBlendFuncSeparate(src, dst, src, dst)
    def glBlendFuncSeparate(self, *func): self.state.update(zip(("src_rgb", "dst_rgb", "src_a", "dst_a"), func))
    def glGetError(self): return self.error
    def glDrawArrays(self, mode, first, count): self.drawn.append((dict(self.state), first, count))
    def __getattr__(self, name): return lambda *args: 0


def test_draw_blends_without_writing_depth_and_puts_the_gl_state_back(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyglet.graphics.shader",
                        SimpleNamespace(Shader=lambda *args: None, ShaderProgram=lambda *args: SimpleNamespace(id=5)))
    gl = FakeGL()
    before = dict(gl.state)
    renderer = SimpleNamespace(gl=gl, camera=SimpleNamespace(pos=(1., 2., 3.)), _sun_direction=np.array([.2, -.3, .9]),
                               _view_matrix=np.eye(4, dtype=np.float32).ravel(), _projection_matrix=np.eye(4, dtype=np.float32).ravel(),
                               _render_scene=lambda objects: None)
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=SimpleNamespace(
        root_link_pos_w=SimpleNamespace(torch=np.zeros((1, 3))), root_link_quat_w=SimpleNamespace(torch=np.array([[0., 0, 0, 1]]))))})
    shown = glass.attach_glass(SimpleNamespace(renderer=renderer), env)
    shown.draw()
    [(during, first, count)] = gl.drawn
    assert (first, count) == (0, 24) and not shown.failed
    assert (during["blend"], during["depth"], during["cull"], during["mask"], during["program"]) == (1, 1, 0, 0, 5)
    assert (during["src_rgb"], during["dst_rgb"]) == (gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
    assert gl.state == before  # depth write, blend, cull, depth test, blend function and program as the viewer left them

    gl.error = 0x502  # a GL error in the pass disables the glass for the frame loop but never raises into render()
    shown.draw()
    assert shown.failed and len(gl.drawn) == 2 and gl.state == before
    shown.draw()
    assert len(gl.drawn) == 2  # disabled until the next attach_glass
