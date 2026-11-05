"""One CPU geometry check: composite coverage, real surfaces, bounds and seed semantics."""
import hashlib
import math
import numpy as np
import pytest
import trimesh
from loadshift_q.mixed_terrain import build_scene,stage_parameters
from loadshift_q.terrain_lookup import surface_heights


def test_composite_geometry_and_seed_contract():
    hashes=[]
    for stage in range(1,10):
        meshes,origin,meta=build_scene(stage,17,.2)
        mesh=trimesh.util.concatenate(meshes)
        assert np.isfinite(mesh.vertices).all() and len(mesh.faces)<12000
        assert set(m.metadata['component'] for m in meshes)=={'ground','rocks','rubble','ledges'}
        assert meta['counts']['rocks']==meta['parameters']['rocks']
        assert meta['counts']['rubble']==meta['parameters']['rubble']
        assert meta['residual_max_slope_deg']<=meta['parameters']['residual_slope_limit_deg']+1.e-6
        assert meta['macro_slope_deg']==meta['parameters']['macro_slope_deg']
        assert (meta['mountain_landforms']['ridge_amplitude_m']>0)==(stage>=6)
        if stage>=6:assert meta['actual_landform_signal_range_m']>.15
        assert np.ptp(meshes[0].vertices[:,2])>.15
        assert all(v>0 for v in meta['region_area_percent'].values())
        points=origin[:2]+np.array([[0,0],[.3,.3],[-.3,.3],[.3,-.3],[-.3,-.3]])
        assert np.allclose(surface_heights(mesh.vertices,mesh.faces,points),origin[2],atol=1.e-8)
        assert np.isclose(np.linalg.norm(np.array(meta['goal_xy'])-origin[:2]),2)
        ledge=surface_heights(mesh.vertices,mesh.faces,np.array(meta['route_ledge_xy'])[None,:])[0]
        assert ledge>=meta['route_ledge_ground_m']+meta['parameters']['step_height_m']-1.e-8
        assert (mesh.vertices[:,:2]>=-.001).all() and (mesh.vertices[:,:2]<=8.001).all()
        hashes.append(hashlib.sha256(mesh.vertices.tobytes()+mesh.faces.tobytes()).hexdigest())
    again=trimesh.util.concatenate(build_scene(9,17,.2)[0])
    other=trimesh.util.concatenate(build_scene(9,18,.2)[0])
    digest=lambda m:hashlib.sha256(m.vertices.tobytes()+m.faces.tobytes()).hexdigest()
    assert digest(again)==hashes[-1] and digest(other)!=hashes[-1]
    assert len(set(hashes))==9
    for bad in (0,10,True,1.5):
        with pytest.raises(ValueError):stage_parameters(bad)
    with pytest.raises(ValueError):build_scene(1,17,float('nan'))


def test_v4_corner_routes_carry_the_stage_grade_and_obstacles():
    """User 2026-10-08: the maps were too gentle. v3 corner routes measured 74 % of the stage grade and 2-11 cm of obstacle on the
    route at stages 1-4 (40 tiles per stage). v4 routes carry the stage grade, and part of the stones and fragments lie on them."""
    from loadshift_q.mixed_terrain import CONTRACT,ROUTE_SHARE,batch_tile_seeds,tile_route
    assert CONTRACT=="mixed-natural-initial-v4"
    for stage in (2,4,6):
        grades=[]
        for seed in batch_tile_seeds(100+stage,12):
            r=tile_route(seed,8.)
            meshes,origin,meta=build_scene(stage,seed,r['heading'],r['distance'],start_xy=r['start_xy'])
            z=surface_heights(meshes[0].vertices,meshes[0].faces,np.array([r['start_xy'],r['goal_xy']]))
            grades.append(math.degrees(math.atan(abs(z[1]-z[0])/r['distance'])))
            for component in ("rocks","rubble"):
                assert meta['route_obstacles'][component]>=.8*round(ROUTE_SHARE[component]*meta['parameters'][component])
            assert meta['macro_gain']>1.
        assert abs(np.mean(grades)-stage_parameters(stage)['macro_slope_deg'])<1.5, (stage,np.mean(grades))
    _,_,legacy=build_scene(4,17,.2)  # short legacy/diagnostic routes keep the plain plane and the clustered stones
    assert legacy['macro_gain']==1. and legacy['route_obstacles']=={"rocks":0,"rubble":0}


def test_v4_ledges_stand_one_step_above_their_own_ground():
    # v3 carried the previous ledge top over lower ground and stood level slabs 0.7-2.3 m above the route at stages 8-9.
    from loadshift_q.mixed_terrain import batch_tile_seeds,tile_route
    for stage in (8,9):
        for seed in batch_tile_seeds(stage,10):
            r=tile_route(seed,8.)
            meshes,_,meta=build_scene(stage,seed,r['heading'],r['distance'],start_xy=r['start_xy'])
            ledges=[q for q in meta['placements'] if q['component']=='ledges']
            ground=surface_heights(meshes[0].vertices,meshes[0].faces,np.array([q['xy'] for q in ledges]))
            # 5 cm: the generator samples its 0.2 m grid bilinearly, the mesh is triangulated (measured up to 2.4 cm apart).
            assert all(q['top_m']-g<=meta['parameters']['step_height_m']+.05 for q,g in zip(ledges,ground))


def test_terrain_parameters_blend_two_stages_for_the_curriculum():
    """trainlog 132: a curriculum stage such as 7.25 takes the ground 25 % of the way from stage 7 to 8; an integer stage is unchanged."""
    from loadshift_q.mixed_terrain import terrain_parameters,_key
    a,b,m=stage_parameters(7),stage_parameters(8),terrain_parameters(7.25)
    assert terrain_parameters(8)==b and terrain_parameters(8.)==b
    assert m['stage']==7.25 and abs(m['rock_height_m']-(a['rock_height_m']+.25*(b['rock_height_m']-a['rock_height_m'])))<1e-12
    assert m['macro_slope_deg']==29. and m['rocks']==round(86+.25*14) and isinstance(m['rocks'],int)
    for bad in (0,9.5,True,'8'):
        with pytest.raises(ValueError):terrain_parameters(bad)
    assert _key(8.,1,0.,5.,(4.,4.))[0]==8 and isinstance(_key(8.,1,0.,5.,(4.,4.))[0],int) and _key(7.25,1,0.,5.,(4.,4.))[0]==7.25
    digest=lambda m:hashlib.sha256(m.vertices.tobytes()+m.faces.tobytes()).hexdigest()
    seven,blend,eight=(trimesh.util.concatenate(build_scene(s,17,.2,5.6,start_xy=(1.,1.))[0]) for s in (7,7.5,8))
    assert len({digest(seven),digest(blend),digest(eight)})==3
    assert build_scene(7.5,17,.2,5.6,start_xy=(1.,1.))[2]['parameters']['stage']==7.5