"""Selected tile display from the actual collision triangles; never changes physics."""
import numpy as np
from scipy.spatial import cKDTree


def tile_faces(vertices,faces,tree,lower):
    lower=np.asarray(lower);upper=lower+8.
    ids=np.asarray(tree.query_ball_point(lower+4.,4.001,p=np.inf),dtype=np.int64)
    triangles=vertices[faces[ids]]
    keep=((triangles>=np.r_[lower-.001,-np.inf])&(triangles<=np.r_[upper+.001,np.inf])).all((1,2))
    return faces[ids[keep]]


class TerrainView:
    def __init__(self,viewer):
        self.viewer=viewer;self.clear()
        renderer=viewer.renderer
        for method in ('_render_scene','_render_shadow_map'):
            original=getattr(renderer,method,None)
            if original is None:continue
            def filtered(objects,*args,_original=original,**kwargs):
                return _original({k:v for k,v in objects.items() if k not in self.hidden},*args,**kwargs)
            setattr(renderer,method,filtered)

    def clear(self):
        for name in getattr(self,'names',()):self.viewer.objects.pop(self.viewer._qualify(name),None)
        self.vertices=self.faces=self.colors=self.tree=self.origins=None
        self.hidden=set();self.names=[];self.index=None

    def bind(self,vertices,faces,colors,origins,start_xy):
        self.clear();self.vertices=vertices;self.faces=faces;self.colors=colors
        self.origins=np.asarray(origins);self.start_xy=np.asarray(start_xy)
        self.tree=cKDTree(vertices[faces].mean(1)[:,:2])
        self.hidden={s.name for s in self.viewer._shape_instances.values() if s.static}
        self.show(0)

    def show(self,index):
        if self.tree is None or self.index==index:return
        import warp as wp
        start=self.start_xy[index] if self.start_xy.ndim==2 else self.start_xy  # per-world routes: one start per world
        self.index=index;lower=self.origins[index,:2]-start
        faces=tile_faces(self.vertices,self.faces,self.tree,lower)
        if not len(faces):raise ValueError('Selected tile has no actual terrain triangles')
        colors=np.rint(self.colors[faces].mean(1)*255).astype(np.uint8)
        for name in self.names:self.viewer.objects.pop(self.viewer._qualify(name),None)
        self.names=[]
        for rgb in np.unique(colors,axis=0):
            selected=faces[(colors==rgb).all(1)]
            ids,inverse=np.unique(selected,return_inverse=True)
            name='loadshift/terrain-'+ '-'.join(map(str,rgb));self.names.append(name)
            self.viewer.log_mesh(name,wp.array(self.vertices[ids],dtype=wp.vec3,device=self.viewer.device),
                wp.array(inverse.ravel().astype(np.int32),dtype=wp.int32,device=self.viewer.device),
                color=tuple(rgb.astype(float)/255),roughness=1.,backface_culling=False)


def attach_terrain(viewer,vertices,faces,colors,origins,start_xy):
    terrain=getattr(viewer.renderer,'_loadshift_terrain',None)
    if terrain is None:terrain=viewer.renderer._loadshift_terrain=TerrainView(viewer)
    terrain.bind(vertices,faces,colors,origins,start_xy)
    return terrain
