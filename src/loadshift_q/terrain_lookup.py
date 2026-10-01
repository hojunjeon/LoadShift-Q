"""Indexed batch terrain height query: the max surface z under many (x, y) goals without scanning every triangle per goal."""
import numpy as np

DEN_MIN=1.e-10          # |2 * projected area| at or below this is vertical/degenerate and skipped
BARY_MIN=-1.e-5         # inclusive barycentric tolerance: u, v and 1-u-v >= -1e-5
BARY_SUM_MAX=1.00001
# A point inside a triangle grown by that tolerance (1+3e-5 about its centroid) is within (2/3)(1+3e-5) of the triangle's
# bbox extent from its centroid, per axis. Centroids are binned at tile size and a goal scans the 3x3 bins around it, so
# every triangle up to 1.5 tiles wide is found; 1.25 keeps a rounding margin and keeps tile-sized floors with float noise
# in the index. Larger faces (global floor, border) stay in a short list that every goal tests.
BIN_REACH=1.25
PAIRS=1<<16             # goal/triangle pairs per vectorized chunk: bounds memory and keeps the temporaries cache-sized

def surface_heights(vertices,faces,goals_xy,tile_size=(8.,8.)):
    """Max z of every non-vertical triangle containing each goal, same maths and tolerances as the original scalar
    delivery_workflow.surface_height. Returns float64 (E,); raises ValueError for bad input or any goal outside the mesh.
    A float32 mesh is evaluated in float32 like the original, any other dtype in float64. The index is built once per call.
    tile_size is the bin size (the terrain sub-terrain size); it only changes speed, never the result."""
    vertices,faces,goals,tile=_checked(vertices,faces,goals_xy,tile_size)
    if not len(goals):return np.empty(0)
    work=np.float32 if vertices.dtype==np.float32 else np.float64
    triangle=vertices[faces].astype(work,copy=False)
    if not np.isfinite(triangle).all():raise ValueError("Triangle vertices must be finite")
    a,b,c=triangle[:,0],triangle[:,1],triangle[:,2]
    p1=b[:,1]-c[:,1];p2=c[:,0]-b[:,0];q1=c[:,1]-a[:,1];q2=a[:,0]-c[:,0]
    den=p1*q2+p2*(a[:,1]-c[:,1])
    keep=np.abs(den)>DEN_MIN
    table=np.stack([c[:,0],c[:,1],p1,p2,q1,q2,den,a[:,2],b[:,2],c[:,2]])[:,keep]
    xy=triangle[:,:,:2][keep].astype(np.float64,copy=False)
    large=((xy.max(1)-xy.min(1))>BIN_REACH*tile).any(1)
    best=np.full(len(goals),-np.inf,dtype=work);found=np.zeros(len(goals),dtype=bool)
    gx=np.ascontiguousarray(goals[:,0],dtype=work);gy=np.ascontiguousarray(goals[:,1],dtype=work)
    binned=np.flatnonzero(~large)
    if binned.size:
        cell=np.floor(xy.mean(1)[binned]/tile)
        if np.abs(cell).max()>=2**30:raise ValueError("tile_size is too small for the mesh extent")
        cell=cell.astype(np.int64);low=cell.min(0);high=cell.max(0);width=high[1]-low[1]+1
        key=(cell[:,0]-low[0])*width+(cell[:,1]-low[1])
        order=np.argsort(key,kind="stable");key=key[order];grid=np.take(table,binned[order],axis=1)
        # Goals beyond the mesh find nothing, so clip them before binning: no overflow, no aliasing onto a real bin.
        home=np.floor(np.clip(goals,(low-2)*tile,(high+3)*tile)/tile).astype(np.int64)
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                near=home+(dx,dy)
                inside=((near>=low)&(near<=high)).all(1)
                at=np.where(inside,(near[:,0]-low[0])*width+(near[:,1]-low[1]),-1)
                start=np.searchsorted(key,at,"left")
                _fold(grid,start,np.searchsorted(key,at,"right")-start,gx,gy,best,found)
    if large.any():
        every=np.flatnonzero(large);far=np.take(table,every,axis=1)
        _fold(far,np.zeros(len(goals),dtype=np.intp),np.full(len(goals),every.size,dtype=np.intp),gx,gy,best,found)
    if not found.all():
        outside=np.flatnonzero(~found);first=int(outside[0])
        raise ValueError(f"Goal lies outside terrain mesh: {outside.size} of {len(goals)} goals, first goals_xy[{first}]=({goals[first,0]:g}, {goals[first,1]:g})")
    return best.astype(np.float64)

def _fold(table,start,count,gx,gy,best,found):
    """Raise best[g] to the max height at goal g over table[:,start[g]:start[g]+count[g]]. Pairs go through in chunks of
    about PAIRS; one goal is never split, so a single huge bin costs what the original per-goal scan cost."""
    ends=np.cumsum(count);done=0
    while done<len(count):
        spent=int(ends[done-1]) if done else 0
        stop=max(done+1,int(np.searchsorted(ends,spent+PAIRS,"right")))
        n=count[done:stop];total=int(n.sum())
        if total:
            owner=np.repeat(np.arange(done,stop),n)
            row=np.arange(total)+np.repeat(start[done:stop]-(np.cumsum(n)-n),n)
            cx,cy,p1,p2,q1,q2,den,az,bz,cz=np.take(table,row,axis=1)
            dx=gx[owner]-cx;dy=gy[owner]-cy
            u=(p1*dx+p2*dy)/den;v=(q1*dx+q2*dy)/den
            hit=np.flatnonzero((u>=BARY_MIN)&(v>=BARY_MIN)&(u+v<=BARY_SUM_MAX))
            if hit.size:
                u,v=u[hit],v[hit]
                height=u*az[hit]+v*bz[hit]+(1-u-v)*cz[hit]
                goal=owner[hit];cut=np.flatnonzero(np.r_[True,goal[1:]!=goal[:-1]])
                goal=goal[cut];best[goal]=np.maximum(best[goal],np.maximum.reduceat(height,cut));found[goal]=True
        done=stop

def _checked(vertices,faces,goals_xy,tile_size):
    vertices=np.asarray(vertices);faces=np.asarray(faces);goals=np.asarray(goals_xy)
    if vertices.ndim!=2 or vertices.shape[1]!=3 or vertices.dtype.kind not in "iuf":raise ValueError("vertices must be an Nx3 real array")
    if faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype.kind not in "iu":raise ValueError("faces must be an Mx3 integer array")
    if faces.size and (faces.min()<0 or faces.max()>=len(vertices)):raise ValueError("faces reference vertices that do not exist")
    if goals.ndim!=2 or goals.shape[1]!=2 or goals.dtype.kind not in "iuf":raise ValueError("goals_xy must be an Ex2 real array")
    goals=goals.astype(np.float64)
    if not np.isfinite(goals).all():raise ValueError("goals_xy must be finite")
    tile=np.asarray(tile_size,dtype=np.float64)
    if tile.shape!=(2,) or not (np.isfinite(tile).all() and (tile>0).all()):raise ValueError("tile_size must be two positive finite lengths")
    return vertices,faces.astype(np.intp,copy=False),goals,tile
