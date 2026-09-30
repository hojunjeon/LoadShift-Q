"""Compose the local ANYmal-C USD with a passive sliding payload."""
from __future__ import annotations
import argparse
from pathlib import Path

def build_box(source: Path, output: Path) -> None:
    """Compound cavity attached to base; cargo is a separate scene rigid object."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    src = Usd.Stage.Open(str(source))
    if not src or not src.GetDefaultPrim():
        raise ValueError("ANYmal source needs a default prim")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output))
    root = UsdGeom.Xform.Define(stage, "/Robot")
    root.GetPrim().GetReferences().AddReference(str(source.resolve()), src.GetDefaultPrim().GetPath())
    stage.SetDefaultPrim(root.GetPrim())
    belly=UsdGeom.Cube.Define(stage,"/Robot/base/belly_pad")
    belly.CreateSizeAttr(1.)
    belly.AddTranslateOp().Set(Gf.Vec3f(0,0,-.105))
    belly.AddScaleOp().Set(Gf.Vec3f(.30,.18,.02))
    belly.CreateDisplayColorAttr([(.15,.18,.20)])
    UsdPhysics.CollisionAPI.Apply(belly.GetPrim())
    box = UsdGeom.Xform.Define(stage, "/Robot/box")
    UsdPhysics.RigidBodyAPI.Apply(box.GetPrim())
    UsdPhysics.MassAPI.Apply(box.GetPrim()).CreateMassAttr(1.0)
    def cube(name, position, size, collision=False, guide=False):
        name=name.replace("-","m").replace(".","_")
        c = UsdGeom.Cube.Define(stage, "/Robot/box/"+name)
        c.CreateSizeAttr(1.0)
        c.AddTranslateOp().Set(Gf.Vec3f(*position))
        c.AddScaleOp().Set(Gf.Vec3f(*size))
        c.CreateDisplayColorAttr([(0.25, 0.80, 0.95)])
        if collision:
            UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        if guide:
            c.CreatePurposeAttr(UsdGeom.Tokens.guide)
        return c
    cube("floor", (0,0,0.24), (0.50,0.36,0.02), True)
    for name,x,y,sx,sy in (("front",.24,0,.02,.36),("rear",-.24,0,.02,.36),
                          ("left",0,.17,.46,.02),("right",0,-.17,.46,.02)):
        cube(name, (x,y,.35), (sx,sy,.20), True, True)
    # ponytail: GL uses RGB only; clear collision panels with cyan rims show the cavity. Use RTX for glass refraction.
    for x in (-.24,.24):
        for y in (-.17,.17):
            cube(f"post_{x}_{y}",(x,y,.35),(.009,.009,.20))
    for z in (.26,.45):
        for y in (-.17,.17): cube(f"rimx_{y}_{z}",(0,y,z),(.48,.009,.009))
        for x in (-.24,.24): cube(f"rimy_{x}_{z}",(x,0,z),(.009,.34,.009))
    joint = UsdPhysics.FixedJoint.Define(stage,"/Robot/box_attach")
    joint.CreateBody0Rel().SetTargets([Sdf.Path("/Robot/base")])
    joint.CreateBody1Rel().SetTargets([Sdf.Path("/Robot/box")])
    stage.GetRootLayer().Save()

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
    p.add_argument("--output", type=Path, default=Path("assets/generated/anymal_c_load.usda"))
    p.add_argument("--payload-mass", type=float, default=8.0)
    p.add_argument("--mode", choices=("empty", "fixed", "sliding"), default="sliding")
    p.add_argument("--offset", type=float, default=0.0)
    a = p.parse_args()
    if a.payload_mass <= 0:
        raise SystemExit("payload mass must be positive")
    build(a.source.resolve(), a.output.resolve(), a.payload_mass, a.mode, a.offset)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
