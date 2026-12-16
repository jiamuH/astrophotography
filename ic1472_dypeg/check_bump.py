"""Is the shoulder near 1.2 h real? Bins of 8 frames against a smooth cubic over 0.75-1.65 h, in each colour, and the same for constant comparison stars. Usage: python3 check_bump.py"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from plot_model import *
w=(t>.75)&(t<1.65); tt=t[w]; ix=np.arange(w.sum())//8; nb=ix.max(); bt=np.array([tt[ix==i].mean() for i in range(nb)]); print('bin centres [h]   ',np.round(bt,2))
s=np.where(use)[0]
for rad in (4,5,6):
    f=Z['flux'][...,list(Z['radii']).index(rad)]; q=-2.5*np.log10(np.where(f>0,f,np.nan))
    for ch,nm in ((0,'red'),(1,'green'),(2,'blue')):
        m_=q[:,:,ch]-np.nanmedian(q[:,s,ch]-np.nanmedian(q[:,s,ch],0),1)[:,None]; D=lambda v:(lambda e:np.array([np.nanmean(e[ix==i]) for i in range(nb)]))(v-np.polyval(np.polyfit(tt-1.2,v,3),tt-1.2))
        c_=np.array([D(m_[w,i]) for i in s if np.isfinite(m_[w,i]).all()and abs(G[i]-10.3)<.6]); print('aperture %d %-5s DY Peg, 1e-3 mag:'%(rad,nm),np.round(1000*D(m_[w,k]),1),'| typical for %d constant stars %.1f'%(len(c_),1000*1.4826*np.median(abs(c_))))
g2=np.linspace(.8,1.7,2000)
for n_ in (3,4,5,6): cc=fit(n_)[0]; sl=np.gradient(A(g2,n_)@cc,g2); i=sl[(g2>1.05)&(g2<1.3)].argmin(); print(n_,'harmonics: slowest fading between 1.05 and 1.30 h is %.2f mag/h at %.2f h; at 1.35 h %.2f'%(sl[(g2>1.05)&(g2<1.3)].min(),g2[(g2>1.05)&(g2<1.3)][i],np.interp(1.35,g2,sl)))
sh=[]; 
for _ in range(400): z_=np.concatenate([r[i:i+8] for i in rng.integers(0,len(r)-7,len(r)//8+1)])[:len(r)]; c4=fit(4)[0]; sl=np.gradient(A(g2,6)@fit(6,y=A(t,4)@c4+z_)[0],g2); u=(g2>1.05)&(g2<1.3); sh.append(np.interp(1.33,g2,sl)-sl[u].min())
c6=fit(6)[0]; sl=np.gradient(A(g2,6)@c6,g2); ob=np.interp(1.33,g2,sl)-sl[(g2>1.05)&(g2<1.3)].min(); print('shoulder strength (slope change) observed %.2f; a 4-wave star plus our noise gives at least that in %.0f%% of trials'%(ob,100*np.mean(np.array(sh)>=ob)))
