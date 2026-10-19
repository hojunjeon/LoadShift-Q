"""Render the actual selected tile, preserve triangles/colors, exclude neighboring worlds."""
from types import SimpleNamespace as NS
import numpy as np
import trimesh
from loadshift_q.mixed_terrain import build_scene
from loadshift_q.goals import corner_mission
from loadshift_q.terrain_visual import TerrainView


def test_selected_tile_and_colors_match_collision_geometry(monkeypatch):
    # this layout packs tiles at an 8 m pitch with no apron; the v11 3 m apron margin applies only to the 14 m training pitch
    import loadshift_q.terrain_visual as tv
    monkeypatch.setattr(tv,'display_margin',lambda:0.)
    route=corner_mission(42)
    mesh=trimesh.util.concatenate(build_scene(2,7,route['heading'],route['distance'],start_xy=route['start_xy'])[0])
    neighbor=mesh.copy();neighbor.apply_translation((8.,0,0))
    combined=trimesh.util.concatenate((mesh,neighbor));v=np.asarray(combined.vertices,dtype=np.float32);f=np.asarray(combined.faces,dtype=np.int32)
    calls={};draws=[]
    def native_mesh(name,p,ids,**kw):
        assert ids.ndim==1, 'Newton accumulate_vertex_normals requires flat triangle indices'
        calls.update({name:(p.numpy(),ids.numpy().reshape(-1,3),kw['color'])})
    viewer=NS(renderer=NS(_render_scene=lambda objects:draws.append(objects),_render_shadow_map=lambda objects:None),
        _shape_instances={'terrain':NS(name='shared-terrain',static=True),'robot':NS(name='robot',static=False)},
        objects={},_qualify=lambda name:name,device='cpu',log_mesh=native_mesh)
    before=v.tobytes()+f.tobytes();view=TerrainView(viewer)
    origins=np.array([route['start_xy'],np.array(route['start_xy'])+[8,0]])
    view.bind(v,f,np.asarray(combined.visual.vertex_colors[:,:3],dtype=np.float32)/255,origins,route['start_xy'])
    rendered=np.concatenate([p[faces] for p,faces,_ in calls.values()])
    assert len(rendered)==len(mesh.faces) and rendered[:,:,0].max()<=8.001
    assert len({rgb for _,_,rgb in calls.values()})==4
    assert before==v.tobytes()+f.tobytes()
    viewer.renderer._render_scene({'shared-terrain':1,'robot':2,'local':3})
    assert draws[-1]=={'robot':2,'local':3}
    calls.clear();view.show(1)
    rendered=np.concatenate([p[faces] for p,faces,_ in calls.values()])
    assert len(rendered)==len(mesh.faces) and rendered[:,:,0].min()>=7.999
