"""Compose the local ANYmal-C USD with a passive sliding payload."""
from __future__ import annotations
import argparse
from pathlib import Path

def build(source: Path, output: Path, payload_mass: float) -> None:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    if not source.exists():
        raise FileNotFoundError(source)
    src = Usd.Stage.Open(str(source))
    default = src.GetDefaultPrim()
    if not default:
        raise RuntimeError("source ANYmal USD must have a default prim")

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output))
    robot = UsdGeom.Xform.Define(stage, "/Robot")
    robot.GetPrim().GetReferences().AddReference(str(source), default.GetPath())
    stage.SetDefaultPrim(robot.GetPrim())

    tray = UsdGeom.Cube.Define(stage, "/Robot/base/loadshift_tray")
    tray.CreateSizeAttr(1.0)
    tray.AddScaleOp().Set(Gf.Vec3f(0.42, 0.24, 0.025))
    tray.AddTranslateOp().Set(Gf.Vec3f(0.0, 0.0, 0.24))
    UsdPhysics.CollisionAPI.Apply(tray.GetPrim())

    payload = UsdGeom.Cube.Define(stage, "/Robot/payload")
    payload.CreateSizeAttr(1.0)
    payload.AddScaleOp().Set(Gf.Vec3f(0.16, 0.12, 0.10))
    payload.AddTranslateOp().Set(Gf.Vec3f(0.0, 0.0, 0.38))
    UsdPhysics.CollisionAPI.Apply(payload.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(payload.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(payload.GetPrim())
    mass.CreateMassAttr(payload_mass)

    joint = UsdPhysics.PrismaticJoint.Define(stage, "/Robot/payload_slide")
    joint.CreateAxisAttr("X")
    joint.CreateLowerLimitAttr(-0.15)
    joint.CreateUpperLimitAttr(0.15)
    joint.CreateBody0Rel().SetTargets([Sdf.Path("/Robot/base")])
    joint.CreateBody1Rel().SetTargets([Sdf.Path("/Robot/payload")])
    joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.38))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))

    stage.GetRootLayer().Save()
    print(output)

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("assets/generated/anymal_c_load.usda"))
    p.add_argument("--payload-mass", type=float, default=8.0)
    a = p.parse_args()
    if a.payload_mass <= 0:
        raise SystemExit("payload mass must be positive")
    build(a.source.resolve(), a.output.resolve(), a.payload_mass)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
