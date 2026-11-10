"""One connected rough-ground scene with clustered stones, fragments and rock ledges.

Static training proxies, not scanned geology or deformable soil. No simulator/GPU dependency.
"""
import math
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter, map_coordinates, distance_transform_edt

CONTRACT = "mixed-natural-initial-v4"
import os as _os
_VARIANT = _os.environ.get('LOADSHIFT_TERRAIN_VARIANT','v16')  # default v16 since 2026-11-10 (stepping-v3, trainlog 143); v13 again after the s8 3200 review (trainlog 142; v15 2800-3200, v14 2026-11-09), v13 since 2026-10-28 (v11 since 2026-10-19 evening: no wall, the ground goes on 3 m)
OBSTACLE_CONTRACT = f"mixed-natural-obstacles-{_VARIANT}" if _VARIANT in ('v8','v9','v10','v11','v12','v13','v14','v15','v16') else "mixed-natural-obstacles-v5"  # v8 fence (removed by the user), v9/v10 rejected
SPACING = .2
SPAWN_BENCH = .65  # radius of the flat spawn disk (m)
GOAL_HALF = .7     # half side of the flat goal square under the landing pad (m)
# v4 (2026-10-08, user: "the maps are too gentle"): share of the stones and fragments laid across a corner route itself.
# v3 kept them in clusters beside the route: 40 tiles per stage measured 2-11 cm of obstacle on the route at stages 1-4.
ROUTE_SHARE = {"rocks": .3, "rubble": .4}
COLORS = {"ground": (142,119,87,255), "rocks": (117,120,116,255),
          "rubble": (151,144,129,255), "ledges": (111,108,96,255)}


def stage_parameters(stage):
    if isinstance(stage, bool) or not isinstance(stage, int) or not 1 <= stage <= 9:
        raise ValueError("stage must be an integer from 1 to 9")
    i = stage-1
    grades=(3,5,8,12,18,24,28,32,36)
    profiles=('요철 흙길','돌 섞인 낮은 사면','불규칙 돌길','암반 구릉','거친 바위 사면',
              '산악 진입 사면','산악 너덜·암반','암반 능선·골','급경사 산악 복합구간')
    return dict(stage=stage, terrain_profile=profiles[i],roughness_m=(.03,.04,.06,.08,.12,.16,.20,.25,.30)[i],
                rock_height_m=(.03,.05,.08,.12,.18,.24,.32,.42,.55)[i],
                rubble_height_m=(.02,.04,.06,.09,.13,.18,.22,.28,.35)[i],
                step_height_m=(.015,.035,.06,.09,.13,.18,.22,.28,.35)[i],
                rocks=(28,35,42,52,62,72,86,100,116)[i],rubble=(12,16,20,24,32,42,54,66,80)[i],
                ledges=3+i//2,mountain_strength=max(0.,(stage-5)/4),
                macro_slope_deg=grades[i],
                residual_slope_limit_deg=4+i,soil_transition_limit_deg=grades[i]+12,
                spacing_m=SPACING)


BLENDED = ('roughness_m','rock_height_m','rubble_height_m','step_height_m','mountain_strength','macro_slope_deg','residual_slope_limit_deg',
           'soil_transition_limit_deg')


def terrain_parameters(stage):
    """stage_parameters, plus the ground between two stages for the training terrain curriculum (stage-8 600 review, 2026-11-05):
    a stage such as 7.25 takes every ground value 25 % of the way from stage 7 to stage 8 (counts rounded). An integer stage is exactly
    stage_parameters. The obstacle and crossing sets of stages 6..9 are the same, so only the ground changes."""
    if isinstance(stage, bool) or not isinstance(stage, (int, float)) or not 1 <= stage <= 9:
        raise ValueError("stage must be a number from 1 to 9")
    if float(stage).is_integer():return stage_parameters(int(stage))
    low = int(math.floor(stage)); w = float(stage)-low
    a, b = stage_parameters(low), stage_parameters(low+1)
    p = dict(a, stage=round(float(stage), 4), terrain_profile=f"{a['terrain_profile']} -> {b['terrain_profile']} {w:.2f}")
    for k in BLENDED:p[k] = a[k]+(b[k]-a[k])*w
    for k in ('rocks','rubble','ledges'):p[k] = int(round(a[k]+(b[k]-a[k])*w))
    return p


def _prism(polygon, bottom, top):
    """A jagged convex stone slab with exact vertical sides and level top."""
    n = len(polygon)
    vertices = np.vstack([np.column_stack([polygon,np.full(n,bottom)]),
                          np.column_stack([polygon,np.full(n,top)])])
    faces = [[0,k+1,k] for k in range(1,n-1)] + [[n,n+k,n+k+1] for k in range(1,n-1)]
    for k in range(n):
        j=(k+1)%n
        faces.extend([[k,j,n+j],[k,n+j,n+k]])
    return trimesh.Trimesh(vertices=vertices,faces=faces,process=False)


def build_scene(stage, seed, heading, distance=2., size=(8.,8.), start_xy=(4.,4.), contract=CONTRACT):
    """Return collision meshes, native tile origin, and measured construction metadata."""
    if contract==OBSTACLE_CONTRACT:
        from loadshift_q.goal_terrain import build_obstacles
        return build_obstacles(stage,seed,heading,distance,size,start_xy)
    if contract!=CONTRACT:raise ValueError('Unknown terrain contract: '+str(contract))
    p = terrain_parameters(stage)
    if tuple(size) != (8.,8.) or not math.isfinite(heading) or not 0 <= distance <= 8.:
        raise ValueError("Expected an 8m tile, finite heading and 0..8m mission")
    rng = np.random.default_rng(seed)
    t = (stage-1)/8
    center=np.array([4.,4.]);spawn=np.asarray(start_xy,dtype=float)
    forward=np.array([math.cos(heading),math.sin(heading)])
    side=np.array([-forward[1],forward[0]]);goal=spawn+distance*forward
    if not np.isfinite(spawn).all() or (spawn<.7).any() or (spawn>7.3).any() or (goal<.7).any() or (goal>7.3).any():
        raise ValueError("Spawn and goal support areas must fit inside the tile")
    axis=np.linspace(0,8,41); x,y=np.meshgrid(axis,axis,indexing="ij")
    xy=np.stack([x,y],axis=-1)
    fields=[]
    for sigma in (1.2,3.4,8.):
        noise=gaussian_filter(rng.normal(size=x.shape),sigma,mode="reflect")
        fields.append(noise/max(float(noise.std()),1.e-9))
    noise=.25*fields[0]+.45*fields[1]+.30*fields[2]
    noise *= p["roughness_m"]/max(float(np.ptp(noise)),1.e-9)
    # Broad asymmetric hills overlap local surface noise; no square pyramid or cell tops.
    hill=center+rng.uniform(-1.4,1.4,2)
    h=noise+(.06+.5*t)*np.exp(-((x-hill[0])/1.7)**2-((y-hill[1])/2.3)**2)
    slope=np.hypot(*np.gradient(h,SPACING))
    h *= min(1.,math.tan(math.radians(p["residual_slope_limit_deg"]))/max(float(slope.max()),1.e-9))
    residual_slope=math.degrees(math.atan(float(np.hypot(*np.gradient(h,SPACING)).max())))
    macro_angle=heading+rng.uniform(-math.pi/6,math.pi/6)
    macro_sign=1 if rng.random()<.5 else -1
    macro_direction=np.array([math.cos(macro_angle),math.sin(macro_angle)])
    # v4: the stage grade is the mean grade of a corner route itself. v3 routes measured 74 % of it (40 tiles per stage): the plane
    # leans up to 30 deg off the route, and the flat spawn disk and goal square take ~1.4 m of the route. Corner routes steepen the
    # plane by exactly those two factors. Short legacy and diagnostic routes keep the plain plane.
    macro_gain=1.
    if distance>=5.:
        macro_gain=distance/(distance-SPAWN_BENCH-GOAL_HALF/np.abs(forward).max())/math.cos(macro_angle-heading)
    h += macro_sign*macro_gain*math.tan(math.radians(p['macro_slope_deg']))*((xy-center)@macro_direction)
    without_landform=h.copy()
    uphill=macro_sign*macro_direction
    across=np.array([-uphill[1],uphill[0]])
    along=(xy-center)@uphill;cross=(xy-center)@across
    strength=p['mountain_strength']
    # A curved ridge and incised gully are landforms, separate from small surface roughness.
    spine=.75+.35*np.sin(along*.85)+.18*np.sin(along*1.9)
    ridge=np.exp(-((cross-spine)/(.95-.2*strength))**2)
    gully=np.exp(-((cross-spine+1.15)/.48)**2)
    h += strength*(1.5*ridge-.65*gully)*(1.+.12*np.sin(along*1.4))
    raw=h.copy()
    sample_raw=lambda point:float(map_coordinates(raw,(np.asarray(point)/SPACING)[:,None],order=1,mode='nearest')[0])
    # Local slope envelopes preserve the large hillside and bound the transitions into benches.
    spawn_distance=np.linalg.norm(xy-spawn,axis=-1)
    spawn_height=sample_raw(spawn+forward*SPAWN_BENCH)
    goal_half=GOAL_HALF
    goal_entry=goal-forward*(goal_half/np.abs(forward).max())
    goal_height=sample_raw(goal_entry)
    spawn_mask=spawn_distance<=SPAWN_BENCH
    goal_mask=np.max(np.abs(xy-goal),axis=-1)<=goal_half
    spawn_distance=distance_transform_edt(~spawn_mask)*SPACING
    goal_distance=distance_transform_edt(~goal_mask)*SPACING
    slope_bound=math.tan(math.radians(p['soil_transition_limit_deg']))
    gap=float(spawn_distance[goal_mask].min())
    goal_height=float(np.clip(goal_height,spawn_height-.85*slope_bound*gap,spawn_height+.85*slope_bound*gap))
    lower=np.maximum(spawn_height-slope_bound*spawn_distance,goal_height-slope_bound*goal_distance)
    upper=np.minimum(spawn_height+slope_bound*spawn_distance,goal_height+slope_bound*goal_distance)
    if (lower>upper+1.e-8).any():raise ValueError('Incompatible spawn and goal benches')
    h=np.clip(raw,lower,upper)

    def height(points):
        points=np.asarray(points)
        return map_coordinates(h,(points/SPACING).T,order=1,mode="nearest")

    def safe(point,radius):
        return (np.linalg.norm(point-spawn)>SPAWN_BENCH+radius and
                np.max(np.abs(point-goal))>.55+radius and
                (point-radius>.12).all() and (point+radius<7.88).all())

    vertices=np.column_stack([x.ravel(),y.ravel(),h.ravel()])
    a=np.arange(40)[:,None]*41+np.arange(40)[None,:]
    faces=np.stack([a,a+41,a+42,a,a+42,a+1],axis=-1).reshape(-1,3)
    ground=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    ground.visual.face_colors=COLORS["ground"];ground.metadata["component"]="ground"
    meshes=[ground]; placements=[]

    # Overlapping natural regions, not four rectangular terrain types.
    rock_centers=[center+forward*.85+side*1.05,center-forward*1.8-side*1.3]
    rubble_center=center+forward*1.3-side*1.25
    ledge_center=center-forward*.4+side*2.
    region_centers=np.array([*rock_centers,rubble_center,ledge_center]) + rng.uniform(-.3,.3,(4,2))
    if strength:
        # Talus profile: fine fragments near the upper apron, larger boulders lower down.
        region_centers=np.array([center-uphill*.8+across*1.1,center-uphill*1.7-across*1.2,
                                 center+uphill*1.35+across*.35,center+uphill*1.2+across*1.7]) + rng.uniform(-.3,.3,(4,2))
    weights=np.stack([np.full(x.shape,.32),
                      np.maximum(*[np.exp(-np.sum(((xy-c)/1.9)**2,axis=-1)) for c in region_centers[:2]]),
                      np.exp(-np.sum(((xy-region_centers[2])/1.5)**2,axis=-1)),
                      np.exp(-np.sum(((xy-region_centers[3])/1.45)**2,axis=-1))])
    labels=weights.argmax(0)
    counts={"rocks":0,"rubble":0,"ledges":0}

    def slab(point,length,width,top,bottom,angle,component):
        angles=np.linspace(0,2*np.pi,8,endpoint=False)+rng.uniform(-.1,.1,8)
        polygon=np.column_stack([np.cos(angles)*length/2,np.sin(angles)*width/2])
        polygon*=rng.uniform(.85,1.1,(8,1))
        # Convex hull keeps all cap fans valid while retaining an irregular outline.
        from scipy.spatial import ConvexHull
        polygon=polygon[ConvexHull(polygon).vertices]
        rotation=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
        polygon=polygon@rotation.T+point
        mesh=_prism(polygon,bottom,top)
        if component=="rubble":
            n=len(polygon)
            direction=rng.uniform(0,2*math.pi)
            slope=math.tan(math.radians(rng.uniform(3.,8.+10*t)))
            roof=top+(polygon-point)@np.array([math.cos(direction),math.sin(direction)])*slope
            roof-=roof.max()-top
            mesh.vertices[n:,2]=roof
            mesh.vertices[:n,2]=min(bottom,float(roof.min())-.03)
        mesh.visual.face_colors=COLORS[component];mesh.metadata["component"]=component
        meshes.append(mesh);counts[component]+=1
        placements.append(dict(component=component,xy=point.tolist(),top_m=float(top),bottom_m=float(bottom)))

    # A narrow fractured ledge lies on the real 2m mission, not only in background scenery.
    route_point=spawn+forward*.95
    route_base=float(height([route_point])[0])
    slab(route_point,.6+.4*t,.16+.08*t,route_base+p["step_height_m"],route_base-.2,
         heading+math.pi/2,"ledges")
    ledge_direction=macro_sign*macro_direction
    for i in range(p["ledges"]-1):
        point=region_centers[3]+ledge_direction*(i-(p["ledges"]-1)/2)*(.35+.18*t)+side*rng.uniform(-.18,.18)
        length=rng.uniform(.7,1.1)+.45*t;width=rng.uniform(.32,.5)+.2*t
        if not safe(point,math.hypot(length,width)/2):
            point=region_centers[3]+side*(.65+i*.42)
        if not safe(point,math.hypot(length,width)/2):continue
        base=float(height([point])[0]);step=p["step_height_m"]*rng.uniform(.75,1.)
        # v4: one step above its own ground. v3 carried the previous ledge top over lower ground (a fallback point or a gully),
        # which stood level slabs 0.7-2.3 m above the route at stages 8-9.
        slab(point,length,width,base+step,base-.2,macro_angle+math.pi/2+rng.uniform(-.3,.3),"ledges")

    # Stones and fragments are placed on the existing ground/bedrock, not floating over it.
    from loadshift_q.terrain_lookup import surface_heights
    bedrock=trimesh.util.concatenate(meshes)
    occupied=[];on_route={"rocks":0,"rubble":0}
    for component,target in (("rocks",p["rocks"]),("rubble",p["rubble"])):
        placed=0;route_target=round(ROUTE_SHARE[component]*target) if distance>=5. else 0;route_tries=0
        for attempt in range(target*80):
            if placed==target:break
            if component=="rocks":radius=rng.uniform(.085+.065*t,.16+.20*t)
            else:radius=rng.uniform(.07+.04*t,.15+.11*t)
            corridor=on_route[component]<route_target and route_tries<route_target*60
            if corridor:
                # Across the route between the spawn disk and the goal square, about one body width to either side.
                route_tries+=1;point=spawn+forward*rng.uniform(.9,distance-.6)+side*rng.normal(0,.4)
            elif component=="rocks":
                c=region_centers[int(rng.integers(0,2))];point=c+rng.normal(0,1.35,2)
            else:
                point=region_centers[2]+rng.normal(0,1.1,2)
            if not safe(point,radius):continue
            if any(np.linalg.norm(point-q)<(.8-.12*strength)*(radius+r) for q,r in occupied):continue
            base=float(surface_heights(bedrock.vertices,bedrock.faces,point[None,:],tile_size=(1.,1.))[0])
            height_m=p["rock_height_m" if component=="rocks" else "rubble_height_m"]*rng.uniform(.35,1.)
            if component=="rocks":height_m=min(height_m,2.5*radius)
            else:height_m=min(height_m,.9*radius)
            if component=="rocks":
                points=rng.normal(size=(18,3));points/=np.linalg.norm(points,axis=1)[:,None]
                points*=np.array([radius,radius*rng.uniform(.65,1.),height_m])
                mesh=trimesh.convex.convex_hull(points)
                mesh.apply_transform(trimesh.transformations.rotation_matrix(rng.uniform(0,2*math.pi),(0,0,1)))
                mesh.apply_translation((point[0],point[1],base+height_m-mesh.vertices[:,2].max()))
                mesh.visual.face_colors=COLORS[component];mesh.metadata["component"]=component
                meshes.append(mesh);counts[component]+=1
                placements.append(dict(component=component,xy=point.tolist(),height_m=float(height_m)))
            else:
                slab(point,radius*2,radius*rng.uniform(.65,1.3),base+height_m,base-.08,
                     rng.uniform(0,2*math.pi),component)
            occupied.append((point,radius));placed+=1;on_route[component]+=corridor
        if placed<target:raise ValueError(f"Insufficient room for {component}: {placed}/{target}")

    assert all(counts[k]>0 for k in counts)
    metadata=dict(contract=CONTRACT,parameters=p,counts=counts,placements=placements,
                  region_area_percent={name:float((labels==i).mean()*100) for i,name in enumerate(("ground","rocks","rubble","ledges"))},
                  ground_height_range_m=[float(h.min()),float(h.max())],
                  ground_max_slope_deg=math.degrees(math.atan(float(np.hypot(*np.gradient(h,SPACING)).max()))),
                  residual_max_slope_deg=residual_slope,macro_slope_deg=p['macro_slope_deg'],macro_gain=macro_gain,route_obstacles=on_route,
                  macro_heading=macro_angle,macro_sign=macro_sign,
                  mountain_landforms=dict(ridge_amplitude_m=1.5*strength,gully_depth_m=.65*strength),
                  actual_landform_signal_range_m=float(np.ptp(h-np.clip(without_landform,lower,upper))),
                  ground_area_above_25deg_percent=float((np.degrees(np.arctan(np.hypot(*np.gradient(h,SPACING))))>25).mean()*100),
                  mission_ground_elevation_delta_m=goal_height-float(height([spawn])[0]),
                  triangles=sum(len(m.faces) for m in meshes),static_objects=True,
                  origin_xy=spawn.tolist(),goal_xy=goal.tolist(),seed=int(seed),
                  route_ledge_xy=route_point.tolist(),route_ledge_ground_m=route_base)
    return meshes,np.array([*spawn,float(height([spawn])[0])]),metadata


# A rough training batch builds hundreds of tiles one after another (~180 ms each at stage 2, 95 s for 529 while the GPU idles). The
# workflow registers the batch's tile seeds and may queue the tiles on worker processes first (prefetch_tiles). build_scene depends only
# on its arguments, so a prefetched tile and an inline one are the same tile. The seeds come from the registered list, not from the global
# stream: build_scene itself draws ~945 global doubles per tile, so global seeds could only ever be drawn one tile at a time. Anything
# not registered (single-world evidence) keeps the generator's global seed stream, as before.
_PREFETCHED={}
_SEEDS=[]
_ROUTES=[]  # route of every tile built since the last clear_prefetch, in generator order (= terrain_origins row-major order)
_GOAL_TILES=[]
_STATS={"queued":0,"hits":0,"misses":0,"worker_errors":0}


def _tile(stage,seed,heading,distance,start_xy,contract=CONTRACT):
    meshes,origin,metadata=build_scene(stage,seed,heading,distance,(8.,8.),start_xy,contract)
    if contract==OBSTACLE_CONTRACT:return meshes,origin,metadata
    return meshes,origin


def _stage(stage):
    """An integer stage stays an int (keys, metadata and JSON keep '8'); a curriculum stage such as 7.25 stays a float."""
    return int(stage) if float(stage).is_integer() else round(float(stage),4)


def _key(stage,seed,heading,distance,start_xy):
    return _stage(stage),int(seed),float(heading),float(distance),tuple(float(v) for v in start_xy)


def batch_tile_seeds(seed,count):
    """The tile seeds of one rough batch, in generator order: a fixed function of the batch seed."""
    rng=np.random.RandomState(seed)
    return [int(rng.randint(0,2**31-1)) for _ in range(count)]


def tile_route(seed,maximum):
    """The corner route of one training tile, a fixed function of its tile seed (goals.ROUTE_SAMPLING)."""
    from loadshift_q.goals import corner_mission
    return corner_mission(seed,maximum)


def _route(per_tile,seed,heading,distance,start_xy):
    if not per_tile:return float(heading),float(distance),tuple(float(v) for v in start_xy)
    route=tile_route(seed,distance)
    return float(route["heading"]),float(route["distance"]),tuple(float(v) for v in route["start_xy"])


def prefetch_tiles(pool,stage,seeds,heading,distance,start_xy,per_tile_route=False,contract=CONTRACT):
    """Register the next batch's tile seeds and queue its tiles on `pool` (an executor, or None to build them inline).

    per_tile_route: each tile takes its own route from tile_route(seed, distance) instead of the shared heading/distance/start."""
    clear_prefetch()
    _SEEDS.extend(reversed(seeds))
    if pool is not None:
        for seed in seeds:
            key=_key(stage,seed,*_route(per_tile_route,seed,heading,distance,start_xy))
            if contract!=CONTRACT:key=(*key,contract)
            _PREFETCHED[key]=pool.submit(_tile,*key)
    _STATS["queued"]=len(_PREFETCHED)
    return _STATS["queued"]


def clear_prefetch():
    for future in _PREFETCHED.values():future.cancel()
    _PREFETCHED.clear();_SEEDS.clear();_ROUTES.clear();_GOAL_TILES.clear();_STATS.update(queued=0,hits=0,misses=0,worker_errors=0)


def prefetch_stats():
    return dict(_STATS)


def built_routes():
    """Routes of the tiles built since the last clear, in generator order."""
    return [dict(r) for r in _ROUTES]


def built_goal_tiles():
    """V5 metadata and distance fields in terrain-origin order (2026-10-11)."""
    return list(_GOAL_TILES)


def mixed_terrain(difficulty,cfg):
    """Native TerrainGenerator callback: the registered batch seeds, else the global seed stream supplies distinct tiles."""
    seed=_SEEDS.pop() if _SEEDS else int(np.random.randint(0,2**31-1))
    heading,distance,start_xy=_route(getattr(cfg,"per_tile_route",False),seed,cfg.heading,cfg.distance,cfg.start_xy)
    _ROUTES.append(dict(seed=int(seed),heading=heading,distance=distance,start_xy=start_xy))
    contract=getattr(cfg,'contract',CONTRACT)
    key=_key(cfg.stage,seed,heading,distance,start_xy)
    if contract!=CONTRACT:key=(*key,contract)
    future=_PREFETCHED.pop(key,None)
    if contract==OBSTACLE_CONTRACT:
        tile=None
        if future is not None:
            try:tile=future.result();_STATS['hits']+=1
            except Exception:_STATS['worker_errors']+=1
        else:_STATS['misses']+=1
        meshes,origin,metadata=tile or build_scene(cfg.stage,seed,heading,distance,cfg.size,start_xy,contract)
        _GOAL_TILES.append(metadata)
        return meshes,origin
    if future is not None:
        try:
            tile=future.result();_STATS["hits"]+=1
            return tile
        except Exception:_STATS["worker_errors"]+=1  # a broken worker never stops training: build the tile here instead
    else:_STATS["misses"]+=1
    meshes,origin,_=build_scene(cfg.stage,seed,heading,distance,cfg.size,start_xy)
    return meshes,origin
