"""Compose the local ANYmal-C USD with a passive sliding payload."""
from __future__ import annotations
import argparse
import math
import os
from pathlib import Path

# 1: belly pad + compound cavity, no bound physics material (every tray face imported at the Newton default mu=1).
# 2: tray floor and walls bound to a portable UsdPhysics material equal to the cargo's (static .12 / dynamic .08).
# 3: visual-only dark-metal mount (rails on the robot's back, four standoffs up to the tray floor); physics unchanged.
BOX_ASSET_VERSION = 3
# Cargo spawner (DeliveryCfg.scene.cargo) authors the same pair. Newton imports dynamicFriction as its single mu, and
# MJWarp mixes two geoms with max(mu), so the tray must not be stickier than the cargo or the cargo never slides.
TRAY_FRICTION = {"static": .12, "dynamic": .08}
_VERSION_KEY = "loadshift:boxAssetVersion"

def box_asset_stale(output: Path, source: Path | None = None) -> str | None:
    """None when the generated box asset matches this builder, else the reason it must be rebuilt."""
    from pxr import Sdf, Usd, UsdShade, UsdPhysics
    if not output.is_file():
        return "missing"
    cached = Sdf.Layer.Find(str(output))
    if cached:  # USD keeps opened layers per process; a rebuild on disk must not be answered from memory
        cached.Reload(True)
    stage = Usd.Stage.Open(str(output))
    prim = stage.GetDefaultPrim() if stage else None
    if not prim:
        return "unreadable or no default prim"
    version = prim.GetCustomDataByKey(_VERSION_KEY)
    if version != BOX_ASSET_VERSION:
        return f"asset version {version} != builder version {BOX_ASSET_VERSION}"
    if not stage.GetPrimAtPath("/Robot/base/belly_pad"):
        return "belly_pad missing"
    tray = ("floor", "front", "rear", "left", "right")
    for name in tray:
        material = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath("/Robot/box/" + name)).ComputeBoundMaterial("physics")[0]
        attrs = UsdPhysics.MaterialAPI(material.GetPrim()) if material else None
        # USD stores friction as float32, so compare with a tolerance rather than ==.
        if not attrs or not (math.isclose(attrs.GetDynamicFrictionAttr().Get() or -1, TRAY_FRICTION["dynamic"], rel_tol=1e-6)
                             and math.isclose(attrs.GetStaticFrictionAttr().Get() or -1, TRAY_FRICTION["static"], rel_tol=1e-6)):
            return f"tray panel {name} lacks the bound cargo-matching physics material"
    if source is not None:
        refs = [ref.assetPath for spec in prim.GetPrimStack() for ref in spec.referenceList.GetAddedOrExplicitItems()]
        if refs != [str(source.resolve())]:
            return f"source reference {refs} != {str(source.resolve())}"
    return None

def ensure_box(source: Path, output: Path) -> bool:
    """Rebuild the generated asset whenever it is missing or older than this builder. True when rebuilt."""
    if box_asset_stale(output, source) is None:
        return False
    build_box(source, output)
    return True

def build_box(source: Path, output: Path) -> None:
    """Compound cavity attached to base; cargo is a separate scene rigid object."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    src = Usd.Stage.Open(str(source))
    if not src or not src.GetDefaultPrim():
        raise ValueError("ANYmal source needs a default prim")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Author beside the target and swap in one step so a crashed build never leaves a half-written asset.
    scratch = output.with_name(output.stem + ".building" + output.suffix)
    scratch.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(scratch))
    root = UsdGeom.Xform.Define(stage, "/Robot")
    root.GetPrim().GetReferences().AddReference(str(source.resolve()), src.GetDefaultPrim().GetPath())
    root.GetPrim().SetCustomDataByKey(_VERSION_KEY, BOX_ASSET_VERSION)
    stage.SetDefaultPrim(root.GetPrim())
    tray_material = UsdShade.Material.Define(stage, "/Robot/tray_material")
    friction = UsdPhysics.MaterialAPI.Apply(tray_material.GetPrim())
    friction.CreateStaticFrictionAttr(TRAY_FRICTION["static"])
    friction.CreateDynamicFrictionAttr(TRAY_FRICTION["dynamic"])
    friction.CreateRestitutionAttr(0.)
    belly=UsdGeom.Cube.Define(stage,"/Robot/base/belly_pad")
    belly.CreateSizeAttr(1.)
    belly.AddTranslateOp().Set(Gf.Vec3f(0,0,-.105))
    belly.AddScaleOp().Set(Gf.Vec3f(.30,.18,.02))
    belly.CreateDisplayColorAttr([(.15,.18,.20)])
    UsdPhysics.CollisionAPI.Apply(belly.GetPrim())
    box = UsdGeom.Xform.Define(stage, "/Robot/box")
    UsdPhysics.RigidBodyAPI.Apply(box.GetPrim())
    UsdPhysics.MassAPI.Apply(box.GetPrim()).CreateMassAttr(1.0)
    def cube(name, position, size, collision=False, guide=False, color=(0.25, 0.80, 0.95)):
        name=name.replace("-","m").replace(".","_")
        c = UsdGeom.Cube.Define(stage, "/Robot/box/"+name)
        c.CreateSizeAttr(1.0)
        c.AddTranslateOp().Set(Gf.Vec3f(*position))
        c.AddScaleOp().Set(Gf.Vec3f(*size))
        c.CreateDisplayColorAttr([color])
        if collision:
            UsdPhysics.CollisionAPI.Apply(c.GetPrim())
            UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(tray_material, UsdShade.Tokens.weakerThanDescendants, "physics")
        if guide:
            c.CreatePurposeAttr(UsdGeom.Tokens.guide)
        return c
    cube("floor", (0,0,0.24), (0.50,0.36,0.02), True)
    for name,x,y,sx,sy in (("front",.24,0,.02,.36),("rear",-.24,0,.02,.36),
                          ("left",0,.17,.46,.02),("right",0,-.17,.46,.02)):
        cube(name, (x,y,.35), (sx,sy,.20), True, True)
    # Newton GL ignores USD opacity and skips guide prims: the panels stay invisible colliders, the cyan rims frame the
    # cavity and glass_visual.attach_glass blends the translucent panels at render time (RTX would take displayOpacity).
    for x in (-.24,.24):
        for y in (-.17,.17):
            cube(f"post_{x}_{y}",(x,y,.35),(.009,.009,.20))
    for z in (.26,.45):
        for y in (-.17,.17): cube(f"rimx_{y}_{z}",(0,y,z),(.48,.009,.009))
        for x in (-.24,.24): cube(f"rimy_{x}_{z}",(x,0,z),(.009,.34,.009))
    # Visual-only mount (no collision, mass or body): the ANYmal back is a ridge (z .12) falling to shoulders (z .07 at |y| .12).
    # Four standoffs sink into the shoulders (z .06) and run up into a plate hung under the floor (z .215-.232, floor underside .23).
    metal = (.11, .11, .11)
    cube("baseplate",(0,0,.2235),(.46,.32,.017),color=metal)
    for x in (-.20,.20):
        for y in (-.12,.12): cube(f"standoff_{x}_{y}",(x,y,.141),(.03,.03,.162),color=metal)
    joint = UsdPhysics.FixedJoint.Define(stage,"/Robot/box_attach")
    joint.CreateBody0Rel().SetTargets([Sdf.Path("/Robot/base")])
    joint.CreateBody1Rel().SetTargets([Sdf.Path("/Robot/box")])
    stage.GetRootLayer().Save()
    del stage
    os.replace(scratch, output)
    if (cached := Sdf.Layer.Find(str(output))):
        cached.Reload(True)

def build(source: Path, output: Path, payload_mass: float, mode: str = "sliding", offset: float = 0.0) -> None:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    if not source.exists():
        raise FileNotFoundError(source)
    if mode not in ("empty", "fixed", "sliding"):
        raise ValueError("unknown payload mode")
    if not 0 < payload_mass < float("inf") or not -0.15 <= offset <= 0.15:
        raise ValueError("invalid payload mass or rail offset")
    src = Usd.Stage.Open(str(source))
    default = src.GetDefaultPrim()
    if not default:
        raise RuntimeError("source ANYmal USD must have a default prim")

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output))
    robot = UsdGeom.Xform.Define(stage, "/Robot")
    robot.GetPrim().GetReferences().AddReference(str(source), default.GetPath())
    stage.SetDefaultPrim(robot.GetPrim())

    source_mass = sum(
        UsdPhysics.MassAPI(prim).GetMassAttr().Get() or 0.0
        for prim in src.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)
    )
    tray = UsdGeom.Cube.Define(stage, "/Robot/tray")
    tray.CreateSizeAttr(1.0)
    tray.AddTranslateOp().Set(Gf.Vec3f(0.0, 0.0, 0.24))
    tray.AddScaleOp().Set(Gf.Vec3f(0.42, 0.24, 0.025))
    UsdPhysics.CollisionAPI.Apply(tray.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(tray.GetPrim())
    UsdPhysics.MassAPI.Apply(tray.GetPrim()).CreateMassAttr(source_mass * 0.03)
    tray_joint = UsdPhysics.FixedJoint.Define(stage, "/Robot/tray_attach")
    tray_joint.CreateBody0Rel().SetTargets([Sdf.Path("/Robot/base")])
    tray_joint.CreateBody1Rel().SetTargets([Sdf.Path("/Robot/tray")])
    tray_joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.24))
    tray_joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    if mode == "empty":
        stage.GetRootLayer().Save()
        return

    payload = UsdGeom.Cube.Define(stage, "/Robot/payload")
    payload.CreateSizeAttr(1.0)
    payload.AddTranslateOp().Set(Gf.Vec3f(offset, 0.0, 0.32))
    payload.AddScaleOp().Set(Gf.Vec3f(0.16, 0.12, 0.10))
    UsdPhysics.CollisionAPI.Apply(payload.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(payload.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(payload.GetPrim())
    mass.CreateMassAttr(payload_mass)

    if mode == "sliding":
        joint = UsdPhysics.PrismaticJoint.Define(stage, "/Robot/payload_slide")
        joint.CreateAxisAttr("X")
        joint.CreateLowerLimitAttr(-0.15)
        joint.CreateUpperLimitAttr(0.15)
    else:
        joint = UsdPhysics.FixedJoint.Define(stage, "/Robot/payload_attach")
    joint.CreateBody0Rel().SetTargets([Sdf.Path("/Robot/base")])
    joint.CreateBody1Rel().SetTargets([Sdf.Path("/Robot/payload")])
    joint.CreateLocalPos0Attr(Gf.Vec3f(offset if mode == "fixed" else 0.0, 0.0, 0.32))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))

    stage.GetRootLayer().Save()
    print(output)

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--payload-mass", type=float, default=8.0)
    p.add_argument("--mode", choices=("empty", "fixed", "sliding"), default="sliding")
    p.add_argument("--offset", type=float, default=0.0)
    p.add_argument("--box", action="store_true", help="delivery tray asset (belly pad + cargo-matching tray material)")
    p.add_argument("--check", action="store_true", help="with --box: report whether the asset is stale, never write")
    a = p.parse_args()
    if a.box:
        output = (a.output or Path("assets/generated/anymal_c_box.usda")).resolve()
        reason = box_asset_stale(output, a.source.resolve())
        if a.check:
            print(reason or "current")
            return 1 if reason else 0
        print(f"rebuilt ({reason})" if ensure_box(a.source.resolve(), output) else "current", output)
        return 0
    if a.payload_mass <= 0:
        raise SystemExit("payload mass must be positive")
    build(a.source.resolve(), (a.output or Path("assets/generated/anymal_c_load.usda")).resolve(), a.payload_mass, a.mode, a.offset)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
