"""terrain_lookup must return exactly what the original per-goal scalar query returned, without scanning every triangle."""
import numpy as np
import pytest
from loadshift_q import terrain_lookup
from loadshift_q.terrain_lookup import surface_heights

def original_surface_height(vertices,faces,x,y):
    """Verbatim copy of scripts/delivery_workflow.surface_height from before the batched lookup replaced its per-goal loop."""
    triangle=vertices[faces]
    a,b,c=triangle[:,0],triangle[:,1],triangle[:,2]
    denominator=(b[:,1]-c[:,1])*(a[:,0]-c[:,0])+(c[:,0]-b[:,0])*(a[:,1]-c[:,1])
    valid=np.abs(denominator)>1.e-10
    a,b,c,denominator=a[valid],b[valid],c[valid],denominator[valid]
    u=((b[:,1]-c[:,1])*(x-c[:,0])+(c[:,0]-b[:,0])*(y-c[:,1]))/denominator
    v=((c[:,1]-a[:,1])*(x-c[:,0])+(a[:,0]-c[:,0])*(y-c[:,1]))/denominator
    inside=(u>=-1.e-5)&(v>=-1.e-5)&(u+v<=1.00001)
    if not inside.any():raise ValueError("Goal lies outside terrain mesh")
    return float((u*a[:,2]+v*b[:,2]+(1-u-v)*c[:,2])[inside].max())

BOX=np.array([[0,1,3],[0,3,2],[4,5,7],[4,7,6],[0,1,5],[0,5,4],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,3,7],[1,7,5]])
CORNER=np.array([[x,y,z] for z in (0,1) for x in (0,1) for y in (0,1)])   # vertex index = 4*z+2*x+y

def merge(*meshes):
    offsets=np.cumsum([0]+[len(m[0]) for m in meshes[:-1]])
    return np.concatenate([m[0] for m in meshes]),np.concatenate([m[1]+o for m,o in zip(meshes,offsets)])

def quads(x0,x1,y0,y1,z):
    """One flat two-triangle floor per element of the (broadcast) arguments."""
    x0,x1,y0,y1,z=np.broadcast_arrays(*(np.atleast_1d(np.asarray(v,dtype=np.float64)) for v in (x0,x1,y0,y1,z)))
    vertices=np.stack([np.stack([x0,x1,x1,x0],1),np.stack([y0,y0,y1,y1],1),np.repeat(z[:,None],4,1)],-1).reshape(-1,3)
    return vertices,(np.array([[0,1,2],[0,2,3]])[None]+4*np.arange(len(x0))[:,None,None]).reshape(-1,3)

def boxes(cx,cy,half,z0,z1):
    """Axis-aligned boxes: 12 triangles each, four of them vertical walls."""
    cx,cy,z0,z1=np.broadcast_arrays(*(np.atleast_1d(np.asarray(v,dtype=np.float64)) for v in (cx,cy,z0,z1)))
    vertices=np.stack([cx[:,None]+(2*CORNER[:,0]-1)*half[0],cy[:,None]+(2*CORNER[:,1]-1)*half[1],
        np.where(CORNER[:,2],z1[:,None],z0[:,None])],-1).reshape(-1,3)
    return vertices,(BOX[None]+8*np.arange(len(cx))[:,None,None]).reshape(-1,3)

def heightfield(x0,y0,cell,rows,cols,height):
    gx,gy=np.meshgrid(x0+cell*np.arange(rows+1),y0+cell*np.arange(cols+1),indexing="ij")
    index=np.arange((rows+1)*(cols+1)).reshape(rows+1,cols+1)
    a,b,c,d=index[:-1,:-1],index[1:,:-1],index[1:,1:],index[:-1,1:]
    return (np.stack([gx,gy,height(gx,gy)],-1).reshape(-1,3),
        np.concatenate([np.stack([a,b,c],-1).reshape(-1,3),np.stack([a,c,d],-1).reshape(-1,3)]))

def random_mesh(seed,dtype,count=500):
    """Overlapping random triangles plus two global-sized faces and two vertical ones (collinear in x/y)."""
    rng=np.random.default_rng(seed)
    triangle=np.concatenate([rng.uniform(-30.,30.,(count,1,2))+rng.normal(0.,3.,(count,3,2)),rng.uniform(-1.,1.,(count,3,1))],2)
    u=triangle[:,1,:2]-triangle[:,0,:2];v=triangle[:,2,:2]-triangle[:,0,:2]
    triangle=triangle[np.abs(u[:,0]*v[:,1]-u[:,1]*v[:,0])>.5]            # float32 barycentrics of a sliver are noise
    big=np.array([[[-70,-70,-.4],[70,-60,-.2],[0,80,-.3]],[[-60,50,.45],[50,70,.4],[10,-60,.5]]],dtype=np.float64)
    wall=np.array([[[1,1,0],[9,5,0],[5,3,40]],[[-8,-8,-3],[-8,6,-3],[-8,-1,30]]],dtype=np.float64)
    triangle=np.concatenate([triangle,big,wall])
    return triangle.reshape(-1,3).astype(dtype),np.arange(3*len(triangle)).reshape(-1,3)

def expected(vertices,faces,goals):
    """The original scalar query per goal: its height, or None where it raised (goal outside the mesh)."""
    heights=[]
    for x,y in goals:
        try:heights.append(original_surface_height(vertices,faces,float(x),float(y)))
        except ValueError:heights.append(None)
    return heights

def assert_matches_original(vertices,faces,goals,**kwargs):
    """Exact equality on every goal the original accepts; the batch raises exactly when the original raised for some goal."""
    want=expected(vertices,faces,goals)
    inside=np.array([h is not None for h in want])
    if not inside.all():
        with pytest.raises(ValueError,match="outside terrain mesh"):surface_heights(vertices,faces,goals,**kwargs)
    got=surface_heights(vertices,faces,goals[inside],**kwargs)
    np.testing.assert_array_equal(got,np.array([h for h in want if h is not None],dtype=np.float64))
    return got,inside

@pytest.mark.parametrize("dtype",[np.float32,np.float64])
def test_slope_matches_plane_and_original(dtype):
    plane=lambda x,y:.3*x-.2*y+1.
    vertices,faces=heightfield(-10.,-6.,.5,48,36,plane)
    goals=np.random.default_rng(3).uniform([-10.,-6.],[14.,12.],(300,2)).astype(dtype)
    got,inside=assert_matches_original(vertices.astype(dtype),faces,goals)
    assert inside.all()
    np.testing.assert_allclose(got,plane(goals[:,0].astype(np.float64),goals[:,1].astype(np.float64)),atol=2.e-5 if dtype==np.float32 else 1.e-12)

@pytest.mark.parametrize("dtype",[np.float32,np.float64])
def test_tile_floors_on_a_negative_world_grid_including_shared_edges(dtype):
    rows,cols,tile=5,4,8.
    ii,jj=np.meshgrid(np.arange(rows),np.arange(cols),indexing="ij")
    x0=(-20.+tile*ii).ravel();y0=(-13.+tile*jj).ravel();z=.05*np.arange(rows*cols)[::-1]-.3      # distinct heights, some below zero
    vertices,faces=quads(x0,x0+tile,y0,y0+tile,z)
    # tile centres, left edges, upper-right corners (shared by up to four tiles or on the mesh border), bottom edges, right edges
    goals=np.stack([np.concatenate([x0+4.,x0,x0+tile,x0+2.5,x0+tile]),np.concatenate([y0+4.,y0+3.5,y0+tile,y0,y0+.125])],1).astype(dtype)
    got,inside=assert_matches_original(vertices.astype(dtype),faces,goals)
    assert inside.all()
    # independent geometry: the closed tile squares that hold the goal, highest floor wins
    want=[z[(x0<=x)&(x<=x0+tile)&(y0<=y)&(y<=y0+tile)].max() for x,y in goals.astype(np.float64)]
    np.testing.assert_allclose(got,want,atol=1.e-6)

@pytest.mark.parametrize("dtype",[np.float32,np.float64])
def test_landing_patch_over_rocks_and_two_tiles_takes_the_top_surface(dtype):
    floors=quads([0.,8.],[8.,16.],0.,8.,[0.,.1])
    vertices,faces=merge(floors,boxes(7.9,3.,(.3,.3),0.,.25),boxes(3.,6.,(.5,.5),0.,.3))
    # landing_terrain: a 1 x 1 x .04 box centred at ceiling+.025 over the highest triangle under its 1 m window
    x,y=7.8,3.;triangle=vertices[faces]
    window=(triangle[:,:,0].min(1)<x+.5)&(triangle[:,:,0].max(1)>x-.5)&(triangle[:,:,1].min(1)<y+.5)&(triangle[:,:,1].max(1)>y-.5)
    ceiling=triangle[window,:,2].max()
    vertices,faces=merge((vertices,faces),boxes(x,y,(.5,.5),ceiling+.005,ceiling+.045))
    inside=np.random.default_rng(5).uniform([7.3,2.5],[8.3,3.5],(60,2))
    outside=np.array([[7.2,3.],[8.4,3.],[8.,3.8],[3.,6.],[3.2,6.2]])      # floor 0, floor .1, shared tile edge, the far rock twice
    goals=np.concatenate([inside,outside]).astype(dtype)
    got,seen=assert_matches_original(vertices.astype(dtype),faces,goals)
    assert seen.all()
    np.testing.assert_allclose(got,[ceiling+.045]*60+[0.,.1,.1,.3,.3],atol=1.e-6)

def test_vertical_and_degenerate_faces_are_skipped_like_the_original():
    floor=quads(0.,8.,0.,8.,0.)
    walls=(np.array([[2.,2.,0.],[6.,2.,0.],[4.,2.,50.],[5.,1.,0.],[5.,7.,0.],[5.,4.,40.]]),np.array([[0,1,2],[3,4,5]]))
    vertices,faces=merge(floor,walls)
    goals=np.array([[4.,2.],[5.,4.],[5.,1.],[3.,3.]])
    got,_=assert_matches_original(vertices,faces,goals)
    np.testing.assert_array_equal(got,np.zeros(4))                          # floor only, and a height of exactly 0 comes back
    with pytest.raises(ValueError,match="outside terrain mesh"):surface_heights(*walls,goals)    # only walls: no surface anywhere
    # the 1e-10 projected-area threshold itself: 2e-10 counts, 5e-11 does not (float64 only)
    for h,top in ((2.e-10,5.),(5.e-11,0.)):
        sliver=(np.array([[0.,0.,5.],[1.,0.,5.],[.5,h,5.]]),np.array([[0,1,2]]))
        got,_=assert_matches_original(*merge(floor,sliver),np.array([[.5,h/2]]))
        assert got[0]==top

@pytest.mark.parametrize("dtype",[np.float32,np.float64])
def test_global_floor_and_border_faces_stay_reachable_and_negative_heights_survive(dtype):
    floor=quads(-100.,100.,-100.,100.,-.75)                                # 200 m faces, far beyond the 8 m tile size
    borders=quads([-100.,40.],[-40.,100.],-100.,100.,.5)
    vertices,faces=merge(floor,borders,boxes([-12.,3.,20.],[5.,-7.,20.],(.5,.5),-.75,[-.2,.3,.1]))
    goals=np.array([[-12.,5.],[3.,-7.],[20.,20.],[0.,0.],[-30.,40.],[-99.9,-99.9],[99.9,99.9],[100.,0.],[-60.,10.],[60.,-10.]]).astype(dtype)
    got,inside=assert_matches_original(vertices.astype(dtype),faces,goals)
    assert inside.all()
    np.testing.assert_allclose(got,[-.2,.3,.1,-.75,-.75,.5,.5,.5,.5,.5],atol=1.e-6)
    # a mesh of nothing but large faces has no binned triangle at all
    np.testing.assert_allclose(surface_heights(*floor,goals[3:5].astype(np.float64)),[-.75,-.75])

@pytest.mark.parametrize("dtype",[np.float32,np.float64])
def test_borders_and_barycentric_tolerance_match_original(dtype):
    vertices=np.array([[0.,0.,1.],[4.,0.,2.],[0.,4.,3.]],dtype=dtype);faces=np.array([[0,1,2]])
    # corners, edge midpoints, then just inside / outside the 1e-5 barycentric tolerance across each edge: x=0 (v), the hypotenuse (u), y=0 (1-u-v)
    goals=np.array([[0.,0.],[4.,0.],[0.,4.],[2.,0.],[0.,2.],[2.,2.],[-3.e-5,1.],[-5.e-5,1.],[2.000015,2.000015],[2.000025,2.000025],
        [1.,-3.e-5],[1.,-5.e-5]],dtype=dtype)
    assert [h is not None for h in expected(vertices,faces,goals)]==[True]*7+[False,True,False,True,False]
    got,inside=assert_matches_original(vertices,faces,goals)
    np.testing.assert_allclose(got[:6],[1.,2.,3.,1.5,2.,2.5],atol=1.e-6)

@pytest.mark.parametrize("tile",[(8.,8.),(3.,5.)])
@pytest.mark.parametrize("scale",[1.,1.25,1.3,1.9])
def test_triangles_wider_than_a_bin_are_found_from_their_far_corners(tile,scale):
    """Right triangles `scale` tiles wide whose centroid sits at the very edge of its bin, so the goals near their far
    corners are as many bins away as possible. Up to the bin reach they are binned, beyond it they are global; either way found."""
    tile=np.array(tile);triangles=[];goals=[];wanted=[]
    for k,(sx,sy) in enumerate([(1,1),(1,-1),(-1,1),(-1,-1)]):
        centre=(np.array([2.+(.999 if sx>0 else .001),-3.+(.999 if sy>0 else .001)])+[100.*k,0.])*tile
        leg=scale*tile*[sx,sy];apex=centre-leg/3
        b=apex+[leg[0],0.];c=apex+[0.,leg[1]]
        triangles.append([[*apex,1.],[*b,2.],[*c,3.]])
        goals+=[centre+.97*(b-centre),centre+.97*(c-centre)];wanted+=[.01*1+.98*2+.01*3,.01*1+.01*2+.98*3]
    triangles=np.array(triangles);goals=np.array(goals)
    got,inside=assert_matches_original(triangles.reshape(-1,3),np.arange(12).reshape(-1,3),goals,tile_size=tuple(tile))
    assert inside.all()
    np.testing.assert_allclose(got,wanted,atol=1.e-9)

def test_outside_goals_raise_with_the_first_offender_named():
    floor=quads(0.,8.,0.,8.,0.)
    with pytest.raises(ValueError,match=r"outside terrain mesh: 2 of 4 goals, first goals_xy\[1\]=\(9, 9\)"):
        surface_heights(*floor,[[1.,1.],[9.,9.],[-1.,3.],[4.,4.]])
    ell=merge(quads(0.,8.,0.,8.,0.),quads(8.,16.,0.,8.,0.),quads(0.,8.,8.,16.,0.))
    assert surface_heights(*ell,[[12.,4.],[4.,12.]]).tolist()==[0.,0.]
    for goal in ([12.,12.],[1.e9,0.],[0.,-1.e9]):                           # the notch of the L, then far away
        with pytest.raises(ValueError,match="outside terrain mesh"):surface_heights(*ell,[goal])
    assert surface_heights(*floor,np.empty((0,2))).shape==(0,)

@pytest.mark.parametrize("tile",[(8.,8.),(3.,5.),(.7,.7),(50.,50.)])      # mixed binned/large, all large, one bin
@pytest.mark.parametrize("mesh_dtype,goal_dtype",[(np.float32,np.float32),(np.float32,np.float64),(np.float64,np.float64)])
def test_random_overlapping_meshes_match_original(tile,mesh_dtype,goal_dtype):
    vertices,faces=random_mesh(11,mesh_dtype)
    goals=np.random.default_rng(12).uniform(-90.,90.,(400,2)).astype(goal_dtype)
    got,inside=assert_matches_original(vertices,faces,goals,tile_size=tile)
    assert 40<inside.sum()<360                                              # covered and uncovered goals both occur

@pytest.mark.parametrize("pairs",[3,97])
def test_chunking_does_not_change_results(monkeypatch,pairs):
    vertices,faces=random_mesh(21,np.float32)
    goals=np.random.default_rng(22).uniform(-90.,90.,(300,2)).astype(np.float32)
    goals=goals[[h is not None for h in expected(vertices,faces,goals)]]
    whole=surface_heights(vertices,faces,goals,tile_size=(3.,5.))
    monkeypatch.setattr(terrain_lookup,"PAIRS",pairs)
    np.testing.assert_array_equal(surface_heights(vertices,faces,goals,tile_size=(3.,5.)),whole)

def test_inputs_are_validated_at_the_boundary():
    v,f=quads(0.,8.,0.,8.,0.);ok=dict(vertices=v,faces=f,goals_xy=[[1.,1.]])
    nan=v.copy();nan[0,0]=np.nan
    cases=[dict(vertices=v[:,:2]),dict(vertices=v.astype(str)),dict(vertices=nan),dict(faces=f.astype(np.float64)),dict(faces=f[:,:2]),
        dict(faces=f+len(v)),dict(faces=f-1),dict(goals_xy=[1.,1.]),dict(goals_xy=[[1.,1.,1.]]),dict(goals_xy=[[np.nan,1.]]),
        dict(goals_xy=[[np.inf,1.]]),dict(tile_size=(8.,)),dict(tile_size=(0.,8.)),dict(tile_size=(8.,-1.)),dict(tile_size=(np.nan,8.)),
        dict(tile_size=8.)]
    for case in cases:
        with pytest.raises(ValueError):surface_heights(**{**ok,**case})
    assert surface_heights(**ok).tolist()==[0.]
    tiny=(np.array([[1.e7,0.,0.],[1.e7+1.e-3,0.,0.],[1.e7,1.e-3,0.]]),np.array([[0,1,2]]))
    with pytest.raises(ValueError,match="too small"):surface_heights(*tiny,[[1.e7,0.]],tile_size=(1.e-3,1.e-3))

def test_8192_tile_batch_is_indexed_and_matches_analytic_heights_and_the_original(monkeypatch):
    """Synthetic 64 x 128 grid of 8 m tiles (floor + 1 m rock each) on a negative world grid; no real terrain is involved."""
    rows,cols,tile=64,128,8.
    rng=np.random.default_rng(8192);floor=rng.uniform(-.5,.5,(rows,cols));rock=rng.uniform(.05,.4,(rows,cols))
    ii,jj=np.meshgrid(np.arange(rows),np.arange(cols),indexing="ij")
    x0=(-256.+tile*ii).ravel();y0=(-512.+tile*jj).ravel();z=floor.ravel()
    vertices,faces=merge(quads(x0,x0+tile,y0,y0+tile,z),boxes(x0+4.,y0+4.,(.5,.5),z,z+rock.ravel()))
    vertices=vertices.astype(np.float32)
    pad=np.pad(floor,((1,0),(1,0)),constant_values=-np.inf)               # the floors below/left of each tile share its edge and corner
    goals=np.concatenate([np.stack([x0+4.,y0+4.],1),np.stack([x0+1.5,y0+6.25],1),np.stack([x0,y0+2.5],1),np.stack([x0,y0],1)]).astype(np.float32)
    want=np.concatenate([z+rock.ravel(),z,np.maximum(floor,pad[:-1,1:]).ravel(),
        np.maximum.reduce([floor,pad[:-1,1:],pad[1:,:-1],pad[:-1,:-1]]).ravel()])
    assert len(goals)==4*8192 and len(faces)==8192*14
    pairs=[];real=terrain_lookup._fold
    monkeypatch.setattr(terrain_lookup,"_fold",lambda table,start,count,*rest:(pairs.append(int(count.sum())),real(table,start,count,*rest))[1])
    got=surface_heights(vertices,faces,goals)
    np.testing.assert_allclose(got,want,atol=1.e-6)
    # every goal only meets its 3 x 3 bins (14 triangles per tile), not the 114k triangles of the whole mesh
    assert sum(pairs)<=len(goals)*9*14
    sample=np.random.default_rng(1).choice(len(goals),40,replace=False)
    np.testing.assert_array_equal(got[sample],[original_surface_height(vertices,faces,float(goals[i,0]),float(goals[i,1])) for i in sample])
