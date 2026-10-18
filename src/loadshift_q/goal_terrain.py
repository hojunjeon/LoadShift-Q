"""Route-corridor boxes, partial trenches and detour walls on v4 ground (2026-10-11)."""
import math
import numpy as np
import trimesh
from scipy.ndimage import map_coordinates
from loadshift_q.geodesic import distance_field, wall_mask


# v7 candidate (stage-5 2200 review, 2026-10-19), diagnostic only until a frozen policy has been validated on it: in v5 the 0.4-0.8 m strips
# between an obstacle and the tile edge (the artificial cliff between 8 x 8 m islands) carried most failures, while 0.8-1.2 m strips were
# harmless (success 0.95-0.98). v6 (snap onto the edge, 1.2 m) was worse and was reverted. v7 keeps every v5 rule and only moves an obstacle
# that leaves a 0.4-0.8 m strip inward until the strip is EDGE_STRIP_M wide. Selected by the environment variable LOADSHIFT_TERRAIN_VARIANT=v7.
import os as _os
TERRAIN_VARIANT=_os.environ.get('LOADSHIFT_TERRAIN_VARIANT','')
EDGE_STRIP_M=.8


def widen_edge_strip(o):
    """v7: move obstacle o inward so that a 0.4-0.8 m strip against a tile edge becomes EDGE_STRIP_M wide. Returns True when it moved."""
    poly=rectangle(o);shift=np.zeros(2)
    for axis in (0,1):
        low,high=poly[:,axis].min(),8.-poly[:,axis].max()
        if .4<=low<EDGE_STRIP_M:shift[axis]=EDGE_STRIP_M-low
        elif .4<=high<EDGE_STRIP_M:shift[axis]=-(EDGE_STRIP_M-high)
    if not shift.any():return False
    o['xy']=(np.asarray(o['xy'])+shift).tolist();return True


def obstacle_parameters(stage):
    if not 1<=stage<=9:raise ValueError('stage must be 1..9')
    return ((0,0,0,0,0,0,0,0,0,0) if stage==1 else
            (1,1,.10,.15,0,0,0,0,0,0) if stage==2 else
            (1,2,.15,.25,1,1,.15,.30,0,0) if stage==3 else
            (1,2,.20,.30,1,1,.20,.40,1,1) if stage==4 else
            (2,2,.25,.35,1,1,.30,.50,1,2) if stage==5 else
            (2,3,.30,.45,1,2,.40,.60,2,3))


def rectangle(o):
    c, s = np.cos(o['yaw']), np.sin(o['yaw'])
    return np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*np.array([o['length'],o['width']])/2 @ np.array([[c,s],[-s,c]])+o['xy']


def draw_obstacles(stage, seed, start, goal):
    """Redraw the whole obstacle set until a safe spawn-to-goal path exists (2026-10-11)."""
    rng=np.random.default_rng(seed^0x60A12011);start=np.asarray(start);goal=np.asarray(goal)
    direction=(goal-start)/np.linalg.norm(goal-start);side=np.array([-direction[1],direction[0]])
    heading=math.atan2(direction[1],direction[0]);p=obstacle_parameters(stage)
    for attempt in range(100):
        objects=[]
        for kind, lo, hi in (('boxes',p[0],p[1]),('trenches',p[4],p[5]),('walls',p[8],p[9])):
            count=int(rng.integers(lo,hi+1))
            for _ in range(count):
                for draw in range(200):
                    if kind=='boxes':length=width=rng.uniform(.6,1.2);height=rng.uniform(p[2],p[3])
                    else:length=rng.uniform(1.,2.5 if kind=='trenches' else 3.);width=rng.uniform(p[6],p[7]) if kind=='trenches' else .2;height=-.4 if kind=='trenches' else 1.
                    point=start+(goal-start)*rng.uniform(.25,.75)+side*rng.uniform(-.35,.35)
                    o=dict(component=kind,xy=point.tolist(),length=float(length),width=float(width),height_m=float(height),yaw=heading+math.pi/2)
                    poly=rectangle(o);radius=np.hypot(length,width)/2
                    if (poly<.4).any() or (poly>7.6).any():continue
                    if TERRAIN_VARIANT=='v7' and widen_edge_strip(o):
                        point=np.asarray(o['xy']);poly=rectangle(o)
                        if (poly<.4).any() or (poly>7.6).any():continue
                    if np.linalg.norm(point-start)<radius+.65 or np.max(np.abs(point-goal))<radius+.7:continue
                    if any(np.linalg.norm(point-np.asarray(q['xy']))<.35 for q in objects):continue
                    if kind=='trenches' and any(q['component']=='trenches' and abs((point-np.asarray(q['xy']))@direction)<(width+q['width'])/2+.05 for q in objects):continue
                    objects.append(o);break
                else:break
            else:continue
            break
        else:
            walls=[o for o in objects if o['component']=='walls'];field=distance_field(goal,walls)
            i,j=np.rint(start/.1).astype(int)
            if np.isfinite(field[i,j]):return objects,field,attempt
    raise ValueError('Cannot place a reachable obstacle set after 100 redraws')


def cut_trench(ground,trench):
    """Clip only intersecting triangles, retaining the coarse mesh and exact 0.4m depth (2026-10-11)."""
    center=np.array([*trench['xy'],0.]);c,s=np.cos(trench['yaw']),np.sin(trench['yaw'])
    axes=(np.array([c,s,0.]),np.array([-s,c,0.]));half=(trench['length']/2,trench['width']/2)
    triangles=ground.vertices[ground.faces];local=np.stack([(triangles-center)@a for a in axes],-1)
    hit=np.ones(len(triangles),bool)
    for k in (0,1):hit&=(local[:,:,k].min(1)<half[k])&(local[:,:,k].max(1)>-half[k])
    vertices=ground.vertices.tolist();faces=ground.faces[~hit].tolist()
    def clip(poly,axis,limit,inside):
        output=[]
        for a,b in zip(poly,np.roll(poly,-1,axis=0)):
            da,db=(a-center)@axis-limit,(b-center)@axis-limit
            ka,kb=(da<=1e-10,db<=1e-10) if inside else (da>=-1e-10,db>=-1e-10)
            if ka:output.append(a)
            if ka!=kb and abs(da-db)>1e-12:output.append(a+(b-a)*da/(da-db))
        return np.asarray(output)
    def emit(poly):
        if len(poly)<3:return
        start=len(vertices);vertices.extend(poly.tolist())
        for j in range(1,len(poly)-1):
            if np.linalg.norm(np.cross(poly[j]-poly[0],poly[j+1]-poly[0]))>1e-12:faces.append([start,start+j,start+j+1])
    for triangle in triangles[hit]:
        inside=triangle
        for axis,limit in ((axes[0],half[0]),(-axes[0],half[0]),(axes[1],half[1]),(-axes[1],half[1])):
            if len(inside)<3:break
            emit(clip(inside,axis,limit,False));inside=clip(inside,axis,limit,True)
        if len(inside)<3:continue
        floor=inside.copy();floor[:,2]-=.4;emit(floor)
        for a,b in zip(inside,np.roll(inside,-1,axis=0)):
            boundary=any(abs(abs((a-center)@axis)-limit)<1e-8 and abs((a-b)@axis)<1e-8 for axis,limit in zip(axes,half))
            if boundary:emit(np.array([a,b,b-[0,0,.4],a-[0,0,.4]]))
    result=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    result.visual.face_colors=ground.visual.face_colors[0];result.metadata['component']='ground'
    return result


def build_obstacles(stage,seed,heading,distance,size,start_xy):
    from loadshift_q.mixed_terrain import build_scene,OBSTACLE_CONTRACT,COLORS,_prism
    if distance<5.:raise ValueError('goal-reach-v1 requires full 5..8m missions')
    meshes,origin,metadata=build_scene(stage,seed,heading,distance,size,start_xy)
    goal=np.asarray(metadata['goal_xy']);objects,field,redraws=draw_obstacles(stage,seed,start_xy,goal)
    trenches=[o for o in objects if o['component']=='trenches']
    ground=meshes[0];raw=ground.vertices[:,2].reshape(41,41)
    def heights(points):return map_coordinates(raw,(np.asarray(points)/.2).T,order=1,mode='nearest')
    if trenches:
        for trench in trenches:meshes[0]=cut_trench(meshes[0],trench)
        # Remove stones spanning a trench; the lowered collision surface must really be open.
        meshes=[meshes[0]]+[m for m in meshes[1:] if not any(wall_mask(m.vertices[:,:2],o,.1).any() for o in trenches)]
    for o in objects:
        if o['component']=='trenches':continue
        polygon=rectangle(o);bottom=float(heights([o['xy']])[0]);top=float(heights(polygon).max())+o['height_m']
        mesh=_prism(polygon,bottom-.2,top);mesh.metadata['component']=o['component'];mesh.visual.face_colors=(113,110,101,255)
        meshes.append(mesh)
    metadata.update(contract=OBSTACLE_CONTRACT,triangles=sum(len(m.faces) for m in meshes),
                    counts={k:sum(m.metadata['component']==k for m in meshes) for k in (*COLORS,'boxes','walls') if k!='ground'},
                    obstacles=objects,wall_footprints=[o for o in objects if o['component']=='walls'],geodesic=field,
                    obstacle_counts={k:sum(o['component']==k for o in objects) for k in ('boxes','trenches','walls')},obstacle_redraws=redraws)
    return meshes,origin,metadata
