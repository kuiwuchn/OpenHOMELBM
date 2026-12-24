import sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'/tmp/chk')
from envs.lbm_datacenter.sim2d import LBM2D, box
U=0.05; nu=0.02
# ── 測試 1：凹形 L 固體 vs 兩個長方形拼成同樣的 L ──
Lpoly=np.array([[-10,-10],[10,-10],[10,-4],[-4,-4],[-4,10],[-10,10]],np.float32)
def chan(solids,steps=3000):
    s=LBM2D(160,60,nu,bc_type=(0,0,1,0),bc_value=[(U,0),(0,0),(0,0),(0,0)],solids=solids,initial_velocity=(U,0.0)); s.step(steps); return s
sA=chan([{"vertices":Lpoly,"position":(60.0,30.0)}])
sB=chan([{"vertices":box(20,6),"position":(60.0,23.0)},{"vertices":box(6,20),"position":(53.0,30.0)}])
fa,fb=sA.fields(),sB.fields()
mask=np.ones((160,60),bool); mask[48:72,18:42]=False                      # 排除固體所在的方框
du=np.abs(fa['u']-fb['u'])[mask].max(); um=np.abs(fa['u']).max()
FA=sA.solid_force(0); FB=[sum(x) for x in zip(sB.solid_force(0),sB.solid_force(1))]
print(f"[凹形 L] 單一 L 多邊形 vs 兩個長方形：流場最大差 {du:.2e}（|u|max={um:.3f}，相對 {du/um:.1e}）")
print(f"        受力 Fx：{FA[0]:+.5f} vs {FB[0]:+.5f}（相對差 {abs(FA[0]-FB[0])/abs(FA[0]):.1e}）；Fy：{FA[1]:+.5f} vs {FB[1]:+.5f}")
# ── 測試 2：L 形場地（用一個超出計算域的大固體填掉右上角）──
nx,ny=140,70
fill={"vertices":box(80,45),"position":(110.0,57.5)}                    # x∈[70,150]、y∈[35,80]
segs={"right":[{"kind":"pressure_outlet","nodes":(1,34),"value":1.0},{"kind":"wall","nodes":(34,ny-1)}]}
s=LBM2D(nx,ny,nu,bc_type=(0,0,0,0),bc_value=[(U,0),(0,0),(0,0),(0,0)],solids=[fill],bc_segments=segs,initial_velocity=(U,0.0))
s.step(8000); f=s.fields(); u,rho=f['u'],f['rho']
fin=float((rho[1,1:ny-1]*u[1,1:ny-1,0]).sum()); fout=float((rho[nx-2,1:34]*u[nx-2,1:34,0]).sum())
print(f"[L 形場地] 8000 步：入口通量 {fin:.3f}、出口通量 {fout:.3f}（{100*(fout-fin)/fin:+.1f}%）；ρ∈[{rho[1:70,1:68].min():.3f},{rho[1:70,1:68].max():.3f}]；有限={bool(np.isfinite(u).all())}")
sp=np.linalg.norm(u,axis=2).T; X,Y=np.meshgrid(np.arange(nx),np.arange(ny))
fig,ax=plt.subplots(figsize=(9,4.6)); im=ax.imshow(sp,origin='lower',cmap='viridis',extent=[0,nx,0,ny],aspect='equal',vmax=0.09)
ax.streamplot(X,Y,u[:,:,0].T,u[:,:,1].T,color='white',density=1.5,linewidth=0.6,arrowsize=0.7)
ax.add_patch(plt.Rectangle((70,35),80,45,color='#444',zorder=5)); ax.set_xlim(0,nx); ax.set_ylim(0,ny); ax.set_title("L-shaped room via a filler solid (grey)")
plt.colorbar(im,ax=ax,fraction=0.04); plt.tight_layout(); plt.savefig('/tmp/exp/Lroom.png',dpi=80); print("圖已存")
