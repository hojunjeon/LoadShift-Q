"""Research checks: native terrain meshes and passive free cargo inside a compound box.

This is geometry/contact validation, not a learned robot mission.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path


def fixed_rock_field(difficulty, cfg):
    """Static faceted-boulder proxy; neither scanned geology nor loose granular rocks."""
    import numpy as np
    import trimesh
    width,length=cfg.size
    ground=trimesh.creation.box((width,length,0.1),
        trimesh.transformations.translation_matrix((width/2,length/2,-0.05)))
    meshes=[ground]
    for _ in range(35+int(35*difficulty)):
        x,y=np.random.uniform((0,0),(width,length))
        if abs(x-width/2)<0.7 and abs(y-length/2)<0.7:
            continue
        rock=trimesh.creation.icosphere(subdivisions=1,radius=1)
        radius=np.random.uniform(0.08,0.18)
        axes=np.array([radius,np.random.uniform(0.07,0.15),np.random.uniform(0.04,0.12)*(0.5+difficulty)])
        rock.vertices*=axes
        rock.vertices+=np.random.uniform(-0.015,0.015,rock.vertices.shape)
        rock=rock.convex_hull
        rock.apply_transform(trimesh.transformations.rotation_matrix(np.random.uniform(0,2*np.pi),(0,0,1)))
        rock.apply_translation((x,y,axes[2]*0.4))
        meshes.append(rock)
    return meshes,np.array([width/2,length/2,0.0])


def terrain_examples(output):
    import numpy as np
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from isaaclab import terrains as t
    from isaaclab.terrains.trimesh.utils import make_box

    families = {
        "slope": t.HfPyramidSlopedTerrainCfg(slope_range=(math.tan(math.radians(5)), math.tan(math.radians(20))), platform_width=1),
        "stairs-up": t.MeshPyramidStairsTerrainCfg(step_height_range=(0.05, 0.18), step_width=0.30, platform_width=1),
        "stairs-down": t.MeshInvertedPyramidStairsTerrainCfg(step_height_range=(0.05, 0.18), step_width=0.30, platform_width=1),
        "blocks": t.MeshRandomGridTerrainCfg(grid_width=0.45, grid_height_range=(0.05, 0.20), platform_width=1),
        "fixed-rocks-proxy": t.SubTerrainBaseCfg(function=fixed_rock_field),
        "rubble-proxy": t.MeshRepeatedBoxesTerrainCfg(
            object_type=make_box,
            object_params_start=t.MeshRepeatedBoxesTerrainCfg.ObjectCfg(num_objects=25, height=0.08, size=(0.35,0.25), max_yx_angle=15),
            object_params_end=t.MeshRepeatedBoxesTerrainCfg.ObjectCfg(num_objects=45, height=0.20, size=(0.5,0.35), max_yx_angle=25),
            platform_width=1, abs_height_noise=(-0.03,0.03)),
        "gap": t.MeshGapTerrainCfg(gap_width_range=(0.05,0.20), platform_width=1),
        "stepping-stones": t.HfSteppingStonesTerrainCfg(stone_height_max=0.15, stone_width_range=(0.35,0.5),
                                                       stone_distance_range=(0.05,0.15), holes_depth=-0.3, platform_width=1),
    }
    fig = plt.figure(figsize=(20,10))
    records = []
    for index, (name, sub) in enumerate(families.items()):
        for trial in range(2):
            seed = 20260930 + index*10 + trial
            np.random.seed(seed)
            torch.manual_seed(seed)
            cfg = t.TerrainGeneratorCfg(seed=seed, size=(6,6), num_rows=1, num_cols=1, use_cache=False,
                                        curriculum=False, horizontal_scale=0.05, vertical_scale=0.002,
                                        sub_terrains={name: sub.copy()})
            mesh = t.TerrainGenerator(cfg, device="cpu").terrain_mesh
            vertices = mesh.vertices.astype(np.float32)
            faces = mesh.faces.astype(np.int32)
            if not np.isfinite(vertices).all():
                raise RuntimeError("non-finite geometry")
            digest = hashlib.sha256(vertices.tobytes()+faces.tobytes()).hexdigest()
            replay_cfg = cfg.copy()
            np.random.seed(seed)
            torch.manual_seed(seed)
            replay = t.TerrainGenerator(replay_cfg, device="cpu").terrain_mesh
            assert digest == hashlib.sha256(replay.vertices.astype(np.float32).tobytes()+replay.faces.astype(np.int32).tobytes()).hexdigest()
            mesh.export(output/f"{name}-{trial}.obj")
            records.append(dict(family=name,trial=trial,seed=seed,sha256=digest,
                                full_mesh_span_m=float(np.ptp(vertices[:,2])), triangle_count=len(faces),
                                verification="static native mesh generation, not GPU traversal"))
            if trial:
                continue
            ax = fig.add_subplot(2,4,index+1,projection="3d")
            top=vertices[faces[mesh.face_normals[:,2]>0.5],2]
            z_min,z_max=float(top.min()),float(top.max())
            colors = plt.get_cmap("terrain")((vertices[faces,2].mean(1)-vertices[:,2].min())/max(float(np.ptp(vertices[:,2])),0.001))
            poly = Poly3DCollection(vertices[faces], facecolors=colors, edgecolors="none")
            ax.add_collection3d(poly)
            ax.set_xlim(-3,3); ax.set_ylim(-3,3)
            ax.set_zlim(z_min-0.04,z_max+0.05)
            ax.set_box_aspect((6,6,max(z_max-z_min,1)))
            ax.view_init(elev=30, azim=-55)
            ax.set_title(f"{name} | seed {seed}")
            ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    for name in families:
        pair=[r for r in records if r["family"]==name]
        # Some regular geometric families may need parameter randomization rather than seed alone.
        pair[0]["distinct_pair"] = pair[1]["distinct_pair"] = pair[0]["sha256"]!=pair[1]["sha256"]
    fig.suptitle("Generated terrain geometry (one of two recorded seeds per family)", fontsize=16)
    fig.tight_layout(rect=(0,0,1,0.985))
    fig.savefig(output/"terrain-reference-gallery.png",dpi=130,bbox_inches="tight")
    plt.close(fig)
    (output/"terrains.json").write_text(json.dumps(records,indent=2),encoding="utf-8")
    return records


def cargo_probe(output, angle):
    import numpy as np
    import warp as wp
    wp.config.enable_backward=False
    import newton
    from pxr import Gf,Usd,UsdGeom,UsdPhysics

    # Five primitives preserve the cavity; a single convex hull would fill it.
    walls=[("floor",(0,0,0),(0.5,0.36,0.02)),
           ("front",(0.24,0,0.11),(0.02,0.36,0.20)),
           ("rear",(-0.24,0,0.11),(0.02,0.36,0.20)),
           ("left",(0,0.17,0.11),(0.46,0.02,0.20)),
           ("right",(0,-0.17,0.11),(0.46,0.02,0.20))]
    tilt=wp.quat_from_axis_angle(wp.vec3(0,1,0),math.radians(angle))
    origin=wp.transform(wp.vec3(0,0,0.5),tilt)
    builder=newton.ModelBuilder()
    cfg=newton.ModelBuilder.ShapeConfig(density=0,mu=0.05,restitution=0,margin=0)
    stage=Usd.Stage.CreateNew(str(output/f"box-contact-{angle}.usda"))
    UsdGeom.SetStageMetersPerUnit(stage,1.0)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    root=UsdGeom.Xform.Define(stage,"/BoxProbe")
    stage.SetDefaultPrim(root.GetPrim())
    for name,pos,size in walls:
        transform=wp.transform_multiply(origin,wp.transform(wp.vec3(*pos),wp.quat_identity()))
        builder.add_shape_box(-1,xform=transform,hx=size[0]/2,hy=size[1]/2,hz=size[2]/2,cfg=cfg,label=name)
        cube=UsdGeom.Cube.Define(stage,f"/BoxProbe/{name}")
        cube.AddTranslateOp().Set(Gf.Vec3d(*transform[:3]))
        cube.AddOrientOp().Set(Gf.Quatf(float(tilt[3]),Gf.Vec3f(*tilt[:3])))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        cube.CreateSizeAttr(1)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    cargo_pos=wp.transform_point(origin,wp.vec3(0,0,0.09))
    cargo=builder.add_body(xform=wp.transform(cargo_pos,tilt),label="free_cargo")
    builder.add_shape_box(cargo,hx=0.06,hy=0.06,hz=0.06,
                          cfg=newton.ModelBuilder.ShapeConfig(density=8/(0.12**3),mu=0.05,restitution=0,margin=0))
    cube=UsdGeom.Cube.Define(stage,"/BoxProbe/free_cargo")
    cube.AddTranslateOp().Set(Gf.Vec3d(*cargo_pos))
    cube.AddOrientOp().Set(Gf.Quatf(float(tilt[3]),Gf.Vec3f(*tilt[:3])))
    cube.AddScaleOp().Set(Gf.Vec3f(0.12,0.12,0.12));cube.CreateSizeAttr(1)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim());UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr(8)
    stage.GetRootLayer().Save()
    with wp.ScopedDevice("cuda:0"):
        model=builder.finalize()
        solver=newton.solvers.SolverMuJoCo(model,use_mujoco_contacts=False,njmax=128,nconmax=64)
        states=[model.state(),model.state()]
        newton.eval_fk(model,model.joint_q,model.joint_qd,states[0])
        control=model.control(); pipeline=newton.CollisionPipeline(model); contacts=pipeline.contacts()
        local=[]
        for step in range(1600):
            states[0].clear_forces()
            pipeline.collide(states[0],contacts)
            solver.step(states[0],states[1],control,contacts,0.0025)
            states.reverse()
            if step%8==0:
                p=states[0].body_q.numpy()[cargo,:3]
                relative=wp.transform_point(wp.transform_inverse(origin),wp.vec3(*p))
                local.append([step*0.0025,*relative])
        values=np.asarray(local)
        assert np.isfinite(values).all()
        assert values[-1,3]>0.04, "cargo fell through the floor"
        assert np.max(np.abs(values[:,1]))<0.24 and np.max(np.abs(values[:,2]))<0.17, "cargo escaped walls"
        if angle:
            assert np.ptp(values[:,1])>0.08, "tilt did not produce meaningful free-cargo movement"
        np.savetxt(output/f"cargo-{angle}.csv",values,delimiter=",",header="time_s,x_box_m,y_box_m,z_box_m",comments="")
        result=dict(angle_deg=angle,physics="Newton/MJWarp GPU with unified contacts",cargo_mass_kg=float(model.body_mass.numpy()[cargo]),
                    x_excursion_m=float(np.ptp(values[:,1])),final_position_box_m=values[-1,1:].tolist(),
                    free_dof=6,external_force=False,pose_overwrite_during_run=False,
                    scope="fixed-box tilt contact bench, not robot transport or inertia validation")
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("runs/experiments/terrain-cargo-research-20260930"))
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    terrains=terrain_examples(args.output)
    probes=[cargo_probe(args.output,angle) for angle in (0,15)]
    (args.output/"cargo-probes.json").write_text(json.dumps(probes,indent=2),encoding="utf-8")
    print(json.dumps(dict(terrain_meshes=len(terrains),cargo_probes=probes),indent=2))


if __name__=="__main__":
    main()
