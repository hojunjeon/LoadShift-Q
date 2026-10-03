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
