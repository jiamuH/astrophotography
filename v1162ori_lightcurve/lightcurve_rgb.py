"""Separate blue, green and red light curves of V1162 Ori (reuses the calibration in lightcurve.py).
Writes plots/v1162ori_lightcurve_rgb.png and v1162ori_lightcurve_rgb.csv. Magnitudes are relative to each channel's mean."""
import sys; sys.argv=['x']
from lightcurve import *
print('--- RGB'); W=2*np.pi*T/pf[0]; gw=2*np.pi*grid/pf[0]
def design(w): return np.column_stack([np.ones(len(w)),np.sin(w),np.cos(w),np.sin(2*w),np.cos(2*w)])
def fit(v): return np.linalg.lstsq(design(W),v,rcond=None)[0]
def shape(s): m_=design(gw)@s; q=(grid>.9)&(grid<1.9); return np.ptp(m_),grid[q][np.argmin(m_[q])]
band={0:BP*0+RP,1:G,2:BP}; nb=np.where(ids==NEIGHBOUR)[0]; NM={0:12.329,1:12.838,2:13.170}; rng=np.random.default_rng(2)
fig,ax=plt.subplots(figsize=(11,8)); cols=[bjd[ok]]; store={}
for ch,name,colr,sh in ((2,'Blue','C0',-.17),(1,'Green','C2',0),(0,'Red','C3',.15)):
    q=E[ch][0][ok,k]; ratio=10**(-.4*(NM[ch]-band[ch][k])); f=10**(-.4*(q-np.mean(q))); fstar=f-ratio/(1+ratio)   # remove constant neighbour light
    v=-2.5*np.log10(fstar); s=fit(v); v=v-s[0]; s[0]=0; r=v-design(W)@s; B=15; bs=[]
    for _ in range(500):
        e=np.concatenate([r[a:a+B] for a in rng.integers(0,len(r)-B,len(r)//B+1)])[:len(r)]; bs.append(shape(fit(design(W)@s+e)))
    a,tmax=shape(s); da,dt=np.std(bs,0); qc=E[ch][0][ok,check]; store[ch]=(a,da,tmax,dt)
    print('%-5s full range %.3f +/- %.3f mag, maximum at %.3f +/- %.3f h, scatter per frame %.4f, comparison star scatter %.4f, comparison stars %d'%(name,a,da,tmax,dt,r.std(),np.std(qc),E[ch][1].sum()))
    cols.append(v); ax.plot(T,v+sh,'.',color=colr,ms=4,alpha=.25); b,e=binned(v); ax.errorbar(binned(T)[0],b+sh,yerr=e,fmt='o',color=colr,ms=6,capsize=3,elinewidth=1.5,label=r'$\rm %s$'%name if sh==0 else r'$\rm %s~(shifted~by~%+.2f)$'%(name,sh))
    ax.plot(grid,design(gw)@s+sh,'k-',lw=2)
bg=cols[1]-cols[3]; s=fit(bg); r=bg-design(W)@s; print('blue minus red colour: range %.3f, scatter per frame %.4f, bluest at %.2f h'%(*[shape(s)[0],r.std()],shape(s)[1]))
np.savetxt('v1162ori_lightcurve_rgb.csv',np.column_stack(cols),delimiter=',',fmt='%.6f',header='BJD_TDB,blue_relative_mag,green_relative_mag,red_relative_mag',comments='')
ax.set_ylim(.31,-.36); ax.set_xlabel(r'$\rm Time~since~first~frame~[hours]$'); ax.set_ylabel(r'$\rm Relative~magnitude~[mag]$')
ax.minorticks_on(); ax.tick_params(which='both',direction='in',top=True,right=True); ax.tick_params(which='major',length=10,width=1.5); ax.tick_params(which='minor',length=5,width=1); ax.legend(fontsize=14,loc='upper left',ncol=3,columnspacing=1)
plt.tight_layout(); plt.savefig('plots/v1162ori_lightcurve_rgb.png',dpi=200)
