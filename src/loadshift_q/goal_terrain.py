"""Route-corridor boxes, partial trenches and detour walls on v4 ground (2026-10-11)."""
import math
import numpy as np
import trimesh
from scipy.ndimage import map_coordinates
from loadshift_q.geodesic import BAND_VERSION, distance_field, wall_mask
from loadshift_q import crossings as _crossings


# v8 (user 2026-10-19: "no falling off the world, like reality"): each 8 x 8 m tile is an island with a 1 m void around it, an artificial
# cliff. v8 closes it with a perimeter fence just outside the walkable tile (FENCE_WIDTH_M wide, FENCE_HEIGHT_M above the highest ground of
# each FENCE_SEGMENT_M piece), so the robot cannot leave its tile and the height scan shows the boundary as a wall. v8 also keeps every v5
# rule and moves an obstacle that leaves a 0.4-0.8 m strip against the edge inward until the strip is EDGE_STRIP_M wide (stage-5 v5 data:
# strips under 0.8 m carried most failures, 0.8-1.2 m strips were harmless; v6 snapped obstacles onto the edge and was reverted).
# Until a frozen policy has been validated on it, v8 is selected by the environment variable LOADSHIFT_TERRAIN_VARIANT=v8.
import os as _os
TERRAIN_VARIANT=_os.environ.get('LOADSHIFT_TERRAIN_VARIANT','v16')  # default v16 since 2026-11-10 (stepping-v3, trainlog 143; v13 again after the s8 3200 review, trainlog 142; v15 2800-3200, v14 2026-11-09 morning; v13 since 2026-10-28, v11 since 2026-10-19 evening); 'v5' = island tiles
if TERRAIN_VARIANT=='v5':TERRAIN_VARIANT=''
EDGE_STRIP_M=.8
FENCE_WIDTH_M=.2
FENCE_HEIGHT_M=1.
FENCE_SEGMENT_M=1.
# v9 (2026-10-19, after the v8 pre-validation: the frozen policy walks the edge bands and hit the v8 fence, validation safety 0.055 -> 0.222):
# "like reality" means the ground goes on. v9 keeps every v5 obstacle and extends the ground APRON_M beyond each tile edge at the edge
# height, so a foot or a body past the edge stands on ground instead of falling into the 1 m void between tiles. No wall is added.
APRON_M=.5
# v10: the 1 m gap between tiles holds both neighbours' apron and fence, so each side gets V10_APRON_M of ground + the fence (0.3 + 0.2 m)
V10_APRON_M=.3
# v11 (user 2026-10-19 evening: "remove the outer walls; the robot must go around obstacles by itself, the other way when one side is narrow;
# being wedged against a wall is absurd"). No wall. The ground goes on V11_APRON_M past every tile edge at the edge height, so there is no
# cliff within reach of a mission and no strip beside an obstacle is closed by the tile edge. Training tiles are spaced 2 x V11_APRON_M
# apart (isolated_terrain.IsolatedTerrainGenerator.tile_gap_m) so neighbouring aprons never overlap. Obstacles are drawn as in v5.
V11_APRON_M=3.
# v12 (candidate, 2026-10-26, user: "it just always detours"): v11 plus crossable obstacles that span the route (crossings.py: ledges to
# climb, gaps to stride); going around them costs about 3 m more than crossing. Other obstacles keep clear of them. Selected only by
# LOADSHIFT_TERRAIN_VARIANT=v12 until a frozen policy has been measured on it; v11 is unchanged.
# v13 (candidate, 2026-10-28, user: "the outer path made so the robot cannot fall off is an easy obstacle-free road, so it detours along it").
# Formal stage-7 2200 and 3200: 6 of 14 missions each left the tile, up to 1.84 m out (trial 7 of 3200 spent 79 % of its time there). The
# apron stays (no cliff, no wall: user 2026-10-19) but is no longer a road: v12 plus (1) the progress field charges APRON_COST per metre on
# the apron, so walking there loses progress while a robot on it still gets a gradient back into the tile (stage-6 800); (2) the apron
# carries the stage's ground roughness, faded in over APRON_RELIEF_RAMP_M from the seam, and its inner APRON_ROCK_BAND_M holds stones and
# fragments at the tile's density. Selected only by LOADSHIFT_TERRAIN_VARIANT=v13 until a policy has been measured on it.
# v14 (2026-11-09, user: "after all this it still does not judge where to put a foot; does a climber rub the wall until a hold catches?"):
# v13 plus one stone field across the route from stage 3 (crossings.STONES_VERSION): a pit with stones in a corridor along the route, so
# a foot that is not placed on a stone finds no support. Training, the validation batch and the formal missions all use it.
# v15 (stage-8 2800 review, 2026-11-09): v14 with the stones along the whole band (crossings.STONES_FULL_VERSION); the stoneless pit beside
# the corridor was a trap (formal trials 3, 4, 11, 12; 63 % of the stage-4 training failures of run 137 ended in it).
# v16 (stepping-v3, 2026-11-10, user: "like climbing: perceive, decide which foot goes where, place it"): v15 with stones-v3 fields
# (crossings.STONES_V3_VERSION: smaller irregular stones, gaps up to 0.40 m, a 0.35 m pit), judged by touchdown_quality.
APRON_VARIANTS=('v11','v12','v13','v14','v15','v16')
CROSSINGS=TERRAIN_VARIANT in ('v12','v13','v14','v15','v16')
ROUGH_APRON=TERRAIN_VARIANT in ('v13','v14','v15','v16')
STONES=TERRAIN_VARIANT in ('v14','v15','v16')
STONES_FULL=TERRAIN_VARIANT in ('v15','v16')
STONES_V3=TERRAIN_VARIANT=='v16'
STONE_COLOR=(128,124,114,255)
APRON_COST=4.
APRON_RELIEF_RAMP_M=.6
# outward vertex rows of the rough apron: 0.2 m over the relief ramp, 0.4 m beyond (a uniform 0.2 m grid doubled the stage-7 tile to 18.5k
# triangles; this keeps the ramp smooth at about 3.5k apron faces)
APRON_RELIEF_ROWS_M=(.2,.4,.6,1.,1.4,1.8,2.2,2.6,3.)
APRON_ROCK_BAND_M=1.6
APRON_VERSION='rough-apron-cost4-v1'


def geodesic_extent():
    """(lower, upper) of the progress field in tile coordinates: the tile and its walkable apron in v11, the tile otherwise."""
    return (-V11_APRON_M,8.+V11_APRON_M) if TERRAIN_VARIANT in APRON_VARIANTS else (0.,8.)


def tile_gap_m():
    """Gap between training tiles for the current variant: room for both neighbours' aprons in v11, 1 m otherwise."""
    return 2.*V11_APRON_M if TERRAIN_VARIANT in APRON_VARIANTS else 1.


def apron_mesh(ground, width=None):
    """v9: flat ground strips and corner squares APRON_M wide around a 41 x 41 (0.2 m) tile ground mesh, at the height of its edge."""
    raw=ground.vertices[:,2].reshape(41,41);a=APRON_M if width is None else width;axis=np.arange(41)*.2
    vertices=[];faces=[]
    def quad(p):
        k=len(vertices);vertices.extend(p);faces.extend([[k,k+1,k+2],[k,k+2,k+3]])
    for i in range(40):
        x0,x1=axis[i],axis[i+1]
        quad([[x0,-a,raw[i,0]],[x1,-a,raw[i+1,0]],[x1,0.,raw[i+1,0]],[x0,0.,raw[i,0]]])
        quad([[x0,8.,raw[i,40]],[x1,8.,raw[i+1,40]],[x1,8.+a,raw[i+1,40]],[x0,8.+a,raw[i,40]]])
        y0,y1=axis[i],axis[i+1]
        quad([[-a,y0,raw[0,i]],[0.,y0,raw[0,i]],[0.,y1,raw[0,i+1]],[-a,y1,raw[0,i+1]]])
        quad([[8.,y0,raw[40,i]],[8.+a,y0,raw[40,i]],[8.+a,y1,raw[40,i+1]],[8.,y1,raw[40,i+1]]])
    for (cx,cy,z) in ((0.,0.,raw[0,0]),(8.,0.,raw[40,0]),(0.,8.,raw[0,40]),(8.,8.,raw[40,40])):
        x0,x1=(cx-a,cx) if cx==0. else (cx,cx+a);y0,y1=(cy-a,cy) if cy==0. else (cy,cy+a)
        quad([[x0,y0,z],[x1,y0,z],[x1,y1,z],[x0,y1,z]])
    mesh=trimesh.Trimesh(vertices=np.asarray(vertices,float),faces=np.asarray(faces),process=False)
    mesh.metadata['component']='apron';mesh.visual.face_colors=ground.visual.face_colors[0];return mesh


# Welded apron (stage-7 1200 review, 2026-10-23). The v11 apron was a separate sheet of 3 m x 0.2 m triangles that met the tile ground
# along the edge without shared vertices. In formal stage-2 trial 8 the right front foot stood "in contact" on that seam 0.10-0.15 m above
# both meshes (other feet on the ground, body level) before the robot rolled over; the same unsupported contact appeared in 6 more formal
# missions (0.14-0.24 m, 1.20 % of rows at the seam, 0.12 % on the apron). The geometry itself matches exactly (seam height difference 0).
# The apron is now a grid with the same heights (0.2 m along the edge to match the ground, APRON_OUTWARD_STEP_M outward, where the height
# is constant), welded into the ground mesh: shared seam vertices, triangles at most 3:1 instead of 15:1, about 1,800 more faces per tile.
APRON_MESH_VERSION='welded-0.2x0.6m-v1'
APRON_OUTWARD_STEP_M=.6


def apron_grid(ground, width, relief=None, rows=None):
    """The apron of apron_mesh as a grid: strips of 40 x n cells along each edge (0.2 m along it, APRON_OUTWARD_STEP_M outward, or at the
    outward distances rows) and n x n corner cells, every vertex at the height of the tile-edge vertex it continues (same surface as
    apron_mesh), plus relief(x, y) when given (v13)."""
    raw=ground.vertices[:,2].reshape(41,41);axis=np.arange(41)*.2
    if rows is None:n=max(1,int(round(width/APRON_OUTWARD_STEP_M)));out=np.arange(1,n+1)*(width/n)
    else:out=np.asarray(rows,float);n=len(out)
    vertices=[];faces=[]
    def patch(xs,ys,zs):
        k=len(vertices);rows,cols=zs.shape
        if relief is not None:zs=zs+relief(*np.meshgrid(xs,ys,indexing='ij'))
        for i in range(rows):
            for j in range(cols):vertices.append([xs[i],ys[j],zs[i,j]])
        for i in range(rows-1):
            for j in range(cols-1):
                a,b,c,d=k+i*cols+j,k+(i+1)*cols+j,k+(i+1)*cols+j+1,k+i*cols+j+1
                faces.extend([[a,b,c],[a,c,d]])
    inner=np.r_[0.,out]
    patch(axis,-inner[::-1],np.repeat(raw[:,0][:,None],n+1,1))           # y < 0 strip
    patch(axis,8.+inner,np.repeat(raw[:,40][:,None],n+1,1))              # y > 8 strip
    patch(-inner[::-1],axis,np.repeat(raw[0,:][None,:],n+1,0))           # x < 0 strip
    patch(8.+inner,axis,np.repeat(raw[40,:][None,:],n+1,0))              # x > 8 strip
    for (xs,ys,z) in ((-inner[::-1],-inner[::-1],raw[0,0]),(8.+inner,-inner[::-1],raw[40,0]),(-inner[::-1],8.+inner,raw[0,40]),(8.+inner,8.+inner,raw[40,40])):
        patch(xs,ys,np.full((n+1,n+1),z))
    mesh=trimesh.Trimesh(vertices=np.asarray(vertices,float),faces=np.asarray(faces),process=False)
    mesh.metadata['component']='apron';mesh.visual.face_colors=ground.visual.face_colors[0];return mesh


def outside_depth(x, y):
    """Distance outside the 8 x 8 m tile (0 on and inside it), in tile coordinates."""
    dx=np.maximum(np.maximum(-x,x-8.),0.);dy=np.maximum(np.maximum(-y,y-8.),0.);return np.hypot(dx,dy)


def apron_relief(stage, seed, width=V11_APRON_M):
    """v13: relief(x, y) of the apron: mixed_terrain's three-scale ground noise with the stage roughness (peak to peak), faded in over
    APRON_RELIEF_RAMP_M outside the tile edge so the seam stays continuous."""
    from scipy.ndimage import gaussian_filter
    from loadshift_q.mixed_terrain import terrain_parameters,SPACING
    rng=np.random.default_rng(seed^0x0A9E13);n=int(round((8.+2*width)/SPACING))+1;fields=[]
    for sigma in (1.2,3.4,8.):
        noise=gaussian_filter(rng.normal(size=(n,n)),sigma,mode='reflect');fields.append(noise/max(float(noise.std()),1e-9))
    noise=.25*fields[0]+.45*fields[1]+.30*fields[2];noise=(noise-noise.mean())*terrain_parameters(stage)['roughness_m']/max(float(np.ptp(noise)),1e-9)
    def relief(x, y):
        r=np.clip(outside_depth(x,y)/APRON_RELIEF_RAMP_M,0.,1.);ramp=r*r*(3-2*r)
        return ramp*map_coordinates(noise,((np.asarray(x)+width)/SPACING,(np.asarray(y)+width)/SPACING),order=1,mode='nearest')
    return relief


def apron_stones(stage, seed, surface, width=V11_APRON_M):
    """v13: stones and fragments on the inner APRON_ROCK_BAND_M of the apron at the tile's mean density (mixed_terrain sizes and shapes),
    standing on surface(points) -> heights. Returns the meshes."""
    from loadshift_q.mixed_terrain import terrain_parameters,COLORS,_prism
    from scipy.spatial import ConvexHull
    p=terrain_parameters(stage);t=(stage-1)/8;rng=np.random.default_rng(seed^0x5A0E13);band=APRON_ROCK_BAND_M
    area=(8.+2*band)**2-64.;meshes=[];occupied=[]
    for component in ('rocks','rubble'):
        target=int(round(p[component]*area/64.));placed=0
        for attempt in range(target*40):
            if placed==target:break
            radius=rng.uniform(.085+.065*t,.16+.20*t) if component=='rocks' else rng.uniform(.07+.04*t,.15+.11*t)
            point=rng.uniform(-band,8.+band,2);depth=float(outside_depth(*point))
            if depth<radius+.05 or depth>band-radius:continue
            if any(np.linalg.norm(point-q)<.8*(radius+r) for q,r in occupied):continue
            ring=point+radius*np.stack((np.cos(np.arange(8)*np.pi/4),np.sin(np.arange(8)*np.pi/4)),-1)
            base=float(surface(np.vstack((point,ring))).min())
            height=p['rock_height_m' if component=='rocks' else 'rubble_height_m']*rng.uniform(.35,1.)
            if component=='rocks':
                height=min(height,2.5*radius);pts=rng.normal(size=(18,3));pts/=np.linalg.norm(pts,axis=1)[:,None]
                pts*=np.array([radius,radius*rng.uniform(.65,1.),height]);mesh=trimesh.convex.convex_hull(pts)
                mesh.apply_transform(trimesh.transformations.rotation_matrix(rng.uniform(0,2*math.pi),(0,0,1)))
                mesh.apply_translation((point[0],point[1],base+height-mesh.vertices[:,2].max()))
            else:
                height=min(height,.9*radius);angles=np.linspace(0,2*np.pi,8,endpoint=False)+rng.uniform(-.1,.1,8)
                poly=np.column_stack([np.cos(angles)*radius,np.sin(angles)*radius*rng.uniform(.65,1.3)/2])*rng.uniform(.85,1.1,(8,1))
                poly=poly[ConvexHull(poly).vertices];a=rng.uniform(0,2*math.pi)
                poly=poly@np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]]).T+point
                mesh=_prism(poly,base-.08,base+height)
            mesh.visual.face_colors=COLORS[component];mesh.metadata['component']=component
            meshes.append(mesh);occupied.append((point,radius));placed+=1
    return meshes


def apron_cost(lower, upper, resolution=.1):
    """v13: (n, n) geodesic cost factor, APRON_COST outside the tile and 1 on it."""
    axis=lower+np.arange(round((upper-lower)/resolution)+1)*resolution;x,y=np.meshgrid(axis,axis,indexing='ij')
    return np.where(outside_depth(x,y)>1e-9,APRON_COST,1.)


def weld(ground, apron):
    """The tile ground and its apron as one mesh with shared seam vertices (APRON_MESH_VERSION)."""
    mesh=trimesh.util.concatenate([ground,apron]);mesh.merge_vertices(digits_vertex=6)
    mesh.metadata['component']='ground';mesh.visual.face_colors=ground.visual.face_colors[0];return mesh


def fence_polygons(offset=0.):
    """Perimeter fence pieces of an 8 x 8 m tile, offset m outside its edge (0: just outside); the bottom and top runs cover the corners."""
    w,o=FENCE_WIDTH_M,offset;lo,hi=-o,8.+o;n=int(round((hi-lo)/FENCE_SEGMENT_M));s=(hi-lo)/n
    box=lambda x0,x1,y0,y1:np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],float)
    pieces=[]
    for k in range(n):
        a,b=lo+k*s,lo+(k+1)*s;a0=a-w if k==0 else a;b1=b+w if k==n-1 else b
        pieces+= [box(a0,b1,lo-w,lo),box(a0,b1,hi,hi+w),box(lo-w,lo,a,b),box(hi,hi+w,a,b)]
    return pieces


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


def field_walls(objects):
    """What the progress field may not cross: the walls and (v14) the stoneless parts of every stone-field pit (crossings.pit_walls)."""
    return [o for o in objects if o['component']=='walls']+[w for o in objects if o['component']=='stones' for w in _crossings.pit_walls(o)]


def draw_obstacles(stage, seed, start, goal):
    """Redraw the whole obstacle set until a safe spawn-to-goal path exists (2026-10-11)."""
    rng=np.random.default_rng(seed^0x60A12011);start=np.asarray(start);goal=np.asarray(goal)
    direction=(goal-start)/np.linalg.norm(goal-start);side=np.array([-direction[1],direction[0]])
    heading=math.atan2(direction[1],direction[0]);p=obstacle_parameters(stage)
    crossing=_crossings.draw(stage,seed,start,goal,*geodesic_extent(),stones=STONES,full=STONES_FULL,v3=STONES_V3) if CROSSINGS else []
    # attempt 100 (s7 3947 restart, 2026-10-29: one tile of a 4608-world batch failed all 100): the same draw without walls. The crossings
    # are drawn once, outside the redraws, so a short route they fill can leave no wall a place in any redraw. Only such tiles change.
    for attempt in range(101):
        objects=[]
        kinds=(('boxes',p[0],p[1]),('trenches',p[4],p[5]),('walls',p[8],p[9])) if attempt<100 else (('boxes',p[0],p[1]),('trenches',p[4],p[5]))
        # v12: the crossings take the middle of the route; walls (the obstacles that must be gone around) are placed first, and a box or a
        # trench without room is left out instead of redrawing the whole set
        for kind, lo, hi in (kinds[::-1] if crossing else kinds):
            count=int(rng.integers(lo,hi+1))
            for _ in range(count):
                for draw in range(200):
                    if kind=='boxes':length=width=rng.uniform(.6,1.2);height=rng.uniform(p[2],p[3])
                    else:length=rng.uniform(1.,2.5 if kind=='trenches' else 3.);width=rng.uniform(p[6],p[7]) if kind=='trenches' else .2;height=-.4 if kind=='trenches' else 1.
                    point=start+(goal-start)*rng.uniform(.25,.75)+side*rng.uniform(-.35,.35)
                    o=dict(component=kind,xy=point.tolist(),length=float(length),width=float(width),height_m=float(height),yaw=heading+math.pi/2)
                    poly=rectangle(o);radius=np.hypot(length,width)/2
                    if (poly<.4).any() or (poly>7.6).any():continue
                    if TERRAIN_VARIANT=='v8' and widen_edge_strip(o):
                        point=np.asarray(o['xy']);poly=rectangle(o)
                        if (poly<.4).any() or (poly>7.6).any():continue
                    if np.linalg.norm(point-start)<radius+.65 or np.max(np.abs(point-goal))<radius+.7:continue
                    if any(np.linalg.norm(point-np.asarray(q['xy']))<.35 for q in objects):continue
                    if crossing and not _crossings.clear_of(o,crossing):continue
                    if kind=='trenches' and any(q['component']=='trenches' and abs((point-np.asarray(q['xy']))@direction)<(width+q['width'])/2+.05 for q in objects):continue
                    objects.append(o);break
                else:
                    if crossing and kind!='walls':continue
                    break
            else:continue
            break
        else:
            walls=field_walls(objects+crossing);lower,upper=geodesic_extent()
            field=distance_field(goal,walls,cost=apron_cost(lower,upper) if ROUGH_APRON else None,lower=lower,upper=upper)
            # the start's cell on the field grid, which begins at `lower` (2026-11-09: start/.1 read the cell 3 m off in v11-v13, mostly free
            # apron; a v14 pit wall reaching into the apron made that wrong cell blocked and a reachable tile failed every redraw)
            i,j=np.rint((start-lower)/.1).astype(int)
            if np.isfinite(field[i,j]):return objects+crossing,field,attempt
    raise ValueError(f'Cannot place a reachable obstacle set after 100 redraws and a wall-free draw (stage {stage}, seed {seed}, '
                     f'start {start.tolist()}, goal {goal.tolist()}, crossings {len(crossing)})')


def cut_trench(ground,trench,depth=.4):
    """Clip only intersecting triangles, retaining the coarse mesh and exact depth (0.4 m; a v14 stone-field pit 0.5 m) (2026-10-11)."""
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
        floor=inside.copy();floor[:,2]-=depth;emit(floor)
        for a,b in zip(inside,np.roll(inside,-1,axis=0)):
            boundary=any(abs(abs((a-center)@axis)-limit)<1e-8 and abs((a-b)@axis)<1e-8 for axis,limit in zip(axes,half))
            if boundary:emit(np.array([a,b,b-[0,0,depth],a-[0,0,depth]]))
    result=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    result.visual.face_colors=ground.visual.face_colors[0];result.metadata['component']='ground'
    return result


# Rock cost (conductor, stage-6 400 review, 2026-10-20). The geodesic field held only the walls, so going around a tall rock lost progress
# reward and time while climbing it kept both: the policy detoured walls and boxes but climbed rocks (user: "it avoids walls but not big
# rocks"). Validation 200 and 400 (1,058 rebuilt tiles): a body-contact failure ended within 0.3 m of a rock of effective height 0.24..0.32 m
# 2.82x as often as at a control point, above 0.32 m 7.86x (25..35 deg slopes alone 3.77x, 9.85x); 0.16..0.24 m 1.33x. The factor 1 + c over
# (radius + ROCK_COST_MARGIN_M) makes the detour no worse than the climb when the climb is risky: a failure costs about 220 and a 1 m detour
# about 2.8, so the break-even detour is 7.6 m (>= 0.32 m, failure +0.097 per encounter) and 2.5 m (0.24..0.32 m, +0.032), over a crossing
# of about 0.95 m: c = 8 and 2.5. The factor never blocks a cell (blocking made 1 of 529 starts unreachable). Effective height: the rock
# mesh top minus the ground under its centre (a stone on a ledge stands above the stage's nominal rock height).
ROCK_COST_VERSION='rock-cost-v1'
# Stage-6 800 review (2026-10-20): v11 lets the robot walk 3 m past the tile edge, but the field was infinite there and in the 0.4 m band
# inside the edge, so progress paid nothing: 22 % of the training non-arrivals at 600..799 ended there, and formal trial 3 (stage 4) stood
# 36 s on the apron 4.2 m from the goal. The field now covers the apron; only its outer 0.4 m (the drop to the next tile) stays blocked.
GEODESIC_EXTENT_VERSION='apron-v1'
ROCK_COST_MARGIN_M=.3
ROCK_COST_BANDS=((.24,2.5),(.32,8.))


def rock_cost(meshes, heights, resolution=.1, lower=0., upper=8.):
    """(n, n) cost factor over the grid of geodesic.distance_field (extent lower..upper) from the rock and rubble meshes, and the rocks it counted."""
    axis=lower+np.arange(round((upper-lower)/resolution)+1)*resolution;x,y=np.meshgrid(axis,axis,indexing='ij');cost=np.ones(x.shape);counted=[]
    for m in meshes:
        if m.metadata.get('component') not in ('rocks','rubble'):continue
        center=m.vertices[:,:2].mean(0);height=float(m.vertices[:,2].max()-heights([center])[0])
        c=max((c for limit,c in ROCK_COST_BANDS if height>=limit),default=0.)
        if not c:continue
        radius=float(np.linalg.norm(m.vertices[:,:2]-center,axis=1).max())
        inside=np.hypot(x-center[0],y-center[1])<=radius+ROCK_COST_MARGIN_M
        cost[inside]=np.maximum(cost[inside],1.+c);counted.append(dict(xy=center.tolist(),height_m=height,radius_m=radius,c=c))
    return cost,counted


def build_obstacles(stage,seed,heading,distance,size,start_xy):
    from loadshift_q.mixed_terrain import build_scene,OBSTACLE_CONTRACT,COLORS,_prism
    if distance<5.:raise ValueError('goal-reach-v1 requires full 5..8m missions')
    meshes,origin,metadata=build_scene(stage,seed,heading,distance,size,start_xy)
    goal=np.asarray(metadata['goal_xy']);objects,field,redraws=draw_obstacles(stage,seed,start_xy,goal)
    trenches=[o for o in objects if o['component'] in ('trenches','gaps')]  # v12 gaps are cut like trenches
    ground=meshes[0];raw=ground.vertices[:,2].reshape(41,41)
    def heights(points):return map_coordinates(raw,(np.asarray(points)/.2).T,order=1,mode='nearest')
    # v14: a stone field on ground steeper than crossings.STONE_GROUND_MAX_DEG is left out (its steps would be unclimbable); the obstacles
    # drawn clear of it keep their places, so that stretch of the route stays plain ground
    steep=[o for o in objects if o['component']=='stones' and _crossings.field_grade_deg(o,lambda p:heights(np.clip(np.asarray(p),0.,8.)))>_crossings.STONE_GROUND_MAX_DEG]
    objects=[o for o in objects if not any(o is q for q in steep)]
    if trenches:
        for trench in trenches:meshes[0]=cut_trench(meshes[0],trench)
        # Remove stones spanning a trench; the lowered collision surface must really be open.
        meshes=[meshes[0]]+[m for m in meshes[1:] if not any(wall_mask(m.vertices[:,:2],o,.1).any() for o in trenches)]
    fields=[o for o in objects if o['component']=='stones']  # v14: the rocks over a stone-field pit go before the rock cost counts them
    meshes=[meshes[0]]+[m for m in meshes[1:] if not any(wall_mask(m.vertices[:,:2],o,.05).any() for o in fields)]
    for o in objects:
        if o['component'] in ('trenches','gaps','stones'):continue
        if o['component']=='curbs':meshes.append(_crossings.curb_mesh(o,heights));meshes[-1].visual.face_colors=(113,110,101,255);continue
        polygon=rectangle(o);bottom=float(heights([o['xy']])[0]);top=float(heights(polygon).max())+o['height_m']
        mesh=_prism(polygon,bottom-.2,top);mesh.metadata['component']=o['component'];mesh.visual.face_colors=(113,110,101,255)
        meshes.append(mesh)
    # The progress field with the tall rocks' crossing cost (stage-6 400); the wall-only field of draw_obstacles still proves reachability.
    lower,upper=geodesic_extent()
    walls=field_walls(objects);cost,costly=rock_cost(meshes,heights,lower=lower,upper=upper)
    if ROUGH_APRON:cost=np.maximum(cost,apron_cost(lower,upper))
    if costly or ROUGH_APRON:field=distance_field(goal,walls,cost=cost,lower=lower,upper=upper)
    if ROUGH_APRON:
        # v13: the welded apron with relief, then stones on it (heights from the relief over the edge-continued ground)
        relief=apron_relief(stage,seed);apron=apron_grid(ground,V11_APRON_M,relief,APRON_RELIEF_ROWS_M)
        def surface(points):
            points=np.asarray(points);return heights(np.clip(points,0.,8.))+relief(points[:,0],points[:,1])
        meshes[0]=weld(meshes[0],apron);meshes.extend(apron_stones(stage,seed,surface))
    elif TERRAIN_VARIANT in APRON_VARIANTS:meshes[0]=weld(meshes[0],apron_grid(ground,V11_APRON_M))
    if fields:
        # v14: the pit is cut through the welded ground and apron; rocks, fragments and ledges over it go; the stones stand on the pit floor
        # with their tops on the ground surface (relief included on the apron)
        ground_z=surface if ROUGH_APRON else (lambda points:heights(np.clip(np.asarray(points),0.,8.)))
        for o in fields:
            depth=o.get('pit_depth_m',_crossings.STONE_PIT_DEPTH_M)  # stones-v3 carries its own (0.35 m)
            meshes[0]=cut_trench(meshes[0],o,depth)
            meshes=[meshes[0]]+[m for m in meshes[1:] if m.metadata.get('component') not in ('rocks','rubble','ledges') or not wall_mask(m.vertices[:,:2],o,.05).any()]
            for k in _crossings.stone_cells(o,lower,upper):
                mesh=_crossings.curb_mesh(k,_crossings.stone_top(k,ground_z),bottom=depth+.1);mesh.metadata['component']='stones'
                mesh.visual.face_colors=STONE_COLOR;meshes.append(mesh)
    elif TERRAIN_VARIANT in ('v9','v10'):meshes.append(apron_mesh(ground,{'v9':APRON_M,'v10':V10_APRON_M}[TERRAIN_VARIANT]))
    if TERRAIN_VARIANT in ('v8','v10'):
        # v10 (2026-10-19): the v9 apron with the fence at its outer edge: the ground goes on APRON_M past the tile edge and nothing
        # can leave the world (v8: fence at the edge, frozen-policy safety 0.222; v9: apron only, 0.155 with falls off the apron edge)
        for polygon in fence_polygons(V10_APRON_M if TERRAIN_VARIANT=='v10' else 0.):
            inner=np.clip(polygon,0.,8.);edge=np.linspace(inner.min(0),inner.max(0),5);ground=heights(edge)
            mesh=_prism(polygon,float(ground.min())-.2,float(ground.max())+FENCE_HEIGHT_M);mesh.metadata['component']='fence'
            mesh.visual.face_colors=(96,92,84,255);meshes.append(mesh)
    metadata.update(contract=OBSTACLE_CONTRACT,triangles=sum(len(m.faces) for m in meshes),
                    counts={k:sum(m.metadata['component']==k for m in meshes) for k in (*COLORS,'boxes','walls') if k!='ground'},
                    obstacles=objects,wall_footprints=[o for o in objects if o['component']=='walls'],geodesic=field,
                    obstacle_counts={k:sum(o['component']==k for o in objects) for k in ('boxes','trenches','walls')+(('curbs','gaps') if CROSSINGS else ())},obstacle_redraws=redraws,
                    geodesic_cost=ROCK_COST_VERSION,costly_rocks=len(costly),apron_mesh=APRON_MESH_VERSION if TERRAIN_VARIANT in APRON_VARIANTS else None,geodesic_lower=lower,geodesic_extent=GEODESIC_EXTENT_VERSION if lower else 'tile-v1',geodesic_band=BAND_VERSION)
    if CROSSINGS:metadata['crossings']=_crossings.VERSION
    if STONES:
        metadata['stones']=_crossings.STONES_V3_VERSION if STONES_V3 else _crossings.STONES_FULL_VERSION if STONES_FULL else _crossings.STONES_VERSION;metadata['stone_fields']=len(fields);metadata['stone_fields_too_steep']=len(steep)
        metadata['counts']['stones']=sum(m.metadata['component']=='stones' for m in meshes)
        metadata['obstacle_counts']['stones']=len(fields)
    if ROUGH_APRON:metadata['apron']=APRON_VERSION
    return meshes,origin,metadata
