import warp as wp, newton, numpy as np, sys, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
wp.config.quiet=True
p=r'vendor\assets\https\omniverse-content-production.s3-us-west-2.amazonaws.com\Assets\Isaac\6.1\Isaac\IsaacLab\Robots\ANYbotics\ANYmal-C\anymal_c.usd'
b=newton.ModelBuilder();b.add_usd(p);m=b.finalize(device='cpu')
labels=m.shape_label if isinstance(m.shape_label,list) else list(b.shape_label)
D={'HAA':[0.,0.,-0.,-0.],'HFE':[.4,-.4,.4,-.4],'KFE':[-.8,.8,-.8,.8]}  # LF LH RF RH
def q_of(scale):
    q=np.zeros(m.joint_coord_count,dtype=np.float32);q[3:7]=[0,0,0,1]
    for i,s in enumerate([7,10,13,16]):
        q[s]=D['HAA'][i];q[s+1]=D['HFE'][i]*scale;q[s+2]=D['KFE'][i]*scale
    return q
def mesh_world(q):
    st=m.state();st.joint_q.assign(q);newton.eval_fk(m,st.joint_q,st.joint_qd,st)
    bq=st.body_q.numpy();out=[]
    for k in range(m.shape_count):
        lab=labels[k]
        if 'visual' not in lab:continue
        src=m.shape_source[k]
        if src is None or not hasattr(src,'vertices'):continue
        v=np.asarray(src.vertices)*m.shape_scale.numpy()[k];f=np.asarray(src.indices).reshape(-1,3)
        def tf(T,x):
            p=T[:3];qx,qy,qz,qw=T[3:]
            R=np.array([[1-2*(qy*qy+qz*qz),2*(qx*qy-qz*qw),2*(qx*qz+qy*qw)],[2*(qx*qy+qz*qw),1-2*(qx*qx+qz*qz),2*(qy*qz-qx*qw)],[2*(qx*qz-qy*qw),2*(qy*qz+qx*qw),1-2*(qx*qx+qy*qy)]])
            return x@R.T+p
        bi=m.shape_body.numpy()[k];v=tf(m.shape_transform.numpy()[k],v)
        if bi>=0:v=tf(bq[bi],v)
        out.append((lab,v,f))
    return out
def ground_and_clear(meshes):
    feet=np.concatenate([v for l,v,f in meshes if 'FOOT' in l]);base=np.concatenate([v for l,v,f in meshes if '/base/' in l or l.endswith('base') or '/anymal/base' in l])
    others=np.concatenate([v for l,v,f in meshes if 'FOOT' not in l])
    g=feet[:,2].min();return g,base[:,2].min()-g,others[:,2].min()-g
poses=[('표준 서기 자세 (기본 자세)',1.),('지금 학습 중인 목표: 기본 × 3.6 (잘못됨)',3.6),('물리적으로 맞는 목표: 기본 × 2.9',2.9)]
plt.rcParams['font.family']='Malgun Gothic'
fig=plt.figure(figsize=(16,13),facecolor='white')
for r,(title,s) in enumerate(poses):
    meshes=mesh_world(q_of(s));g,clr,low=ground_and_clear(meshes)
    print(title,'belly(base bottom) clearance %.3f m, lowest non-foot part %.3f m above feet'%(clr,low))
    for c,(view,el,az) in enumerate([('옆',0,-90),('앞',0,0),('비스듬히',22,-55)]):
        ax=fig.add_subplot(3,3,r*3+c+1,projection='3d')
        for lab,v,f in meshes:
            sel=f[::max(1,len(f)//1500)]
            col='#d9534f' if ('base' in lab) else ('#333333' if 'FOOT' in lab else '#555b66')
            ax.add_collection3d(Poly3DCollection(v[sel],facecolor=col,edgecolor='none',alpha=.9))
        xx,yy=np.meshgrid([-.7,.7],[-.6,.6]);ax.plot_surface(xx,yy,np.full_like(xx,g),color='#d8c49a',alpha=.35)
        ax.set_xlim(-.6,.6);ax.set_ylim(-.6,.6);ax.set_zlim(g,g+1.2*0+ .9);ax.set_box_aspect((1,1,.75));ax.view_init(el,az);ax.set_axis_off()
        ax.set_title(f'{title}\n{view} | 배 간격 {clr:.2f} m' if c==0 else view,fontsize=11)
fig.tight_layout();fig.savefig(sys.argv[1],dpi=110);print('saved')
