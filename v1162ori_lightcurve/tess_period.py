"""Period of TYC 5333-24-1 from the TESS light curves in archives/ (uncorrected aperture flux, so slow variations are not filtered out) -> plots/tyc5333_tess.png"""
import glob,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from astropy.io import fits; from astropy.timeseries import LombScargle
from astropy.time import Time
A='/Users/jiamuh/python/astrophotography/v1162ori_lightcurve/archives/'; S={}
for s in ('0006','0032','0098'):
    h=fits.open(glob.glob(A+'hlsp_qlp*s%s*'%s)[0])[1]; d=h.data; t=d['TIME'].astype(float); q=d['QUALITY']&0xFFF; det='KSPSAP_FLUX' if 'KSPSAP_FLUX' in d.columns.names else 'DET_FLUX'
    for nm in ('SAP_FLUX',det):
        f=d[nm].astype(float); k=np.isfinite(t)&np.isfinite(f)&(q==0); T,F=t[k],f[k]/np.median(f[k]); n=max(1,int(round(1/48/np.median(np.diff(T))))); m=len(T)//n; T,F=T[:m*n].reshape(m,n).mean(1),np.median(F[:m*n].reshape(m,n),1); g=abs(F-np.median(F))<6*1.4826*np.median(abs(F-np.median(F))); T,F=T[g],F[g]
        # straight line per half sector taken out together with the sine
        half=T>T[np.argmax(np.diff(T))]+1e-6 if np.diff(T).max()>.5 else T>np.median(T); B=np.column_stack([~half,half,np.where(half,0,T-T[0]),np.where(half,T-T[-1],0)]).astype(float); P=np.geomspace(.1,14,6000); x=[]
        c0=((F-B@np.linalg.lstsq(B,F,rcond=None)[0])**2).sum()
        for p in P: C=np.column_stack([B,np.sin(2*np.pi*T/p),np.cos(2*np.pi*T/p)]); x.append(1-((F-C@np.linalg.lstsq(C,F,rcond=None)[0])**2).sum()/c0)
        x=np.array(x); i=[j for j in range(1,len(x)-1) if x[j]>x[j-1] and x[j]>x[j+1]]; i=sorted(i,key=lambda j:-x[j])[:4]
        print('sector %s %-12s %s to %s, 5-95%% range %.3f mag; best periods [days] (share of variation explained):'%(s,nm,Time(T[0]+2457000,format='jd').iso[:10],Time(T[-1]+2457000,format='jd').iso[:10],2.5*np.log10(np.percentile(F,95)/np.percentile(F,5))),', '.join('%.3f (%.2f)'%(P[j],x[j]) for j in i)); S[s,nm]=(T,F)
plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20}); plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
fig,ax=plt.subplots(figsize=(13,8))
for n,(s,c,l) in enumerate((('0006','C0',r'$\rm 2018~December$'),('0032','C2',r'$\rm 2020~November$'),('0098','C3',None))):
    T,F=S[s,'SAP_FLUX']; y=-2.5*np.log10(F); b=Time(T[0]+2457000,format='jd').datetime; ax.plot(T-T[0],y-np.median(y)+.3*n,'.',color=c,ms=5,label=r'$\rm %d~%s$'%(b.year,b.strftime('%B')))
from check_tyc5333_period import T as to,Y as yo   # our two nights: hours since the first frame, magnitude on the shared scale
PR=.597
def sine(t,y,half=None):
    B=[np.ones(len(t))] if half is None else [~half,half,np.where(half,0,t-t[0]),np.where(half,t-t[-1],0)]
    B=np.column_stack(B+[np.sin(2*np.pi*t/PR),np.cos(2*np.pi*t/PR)]).astype(float); c=np.linalg.lstsq(B,y,rcond=None)[0]; a=np.hypot(*c[-2:]); p0=np.arctan2(-c[-2],-c[-1])/(2*np.pi)   # phase of maximum light (minimum magnitude)
    return y-B[:,:-2]@c[:-2],a,(t/PR-p0)%1
yo_,ao,po=sine(to/24,yo); ax.plot(to/24,yo_+.9,'.',color='k',ms=5,label=r'$\rm 2026~December~(ours,~green)$')
ax.invert_yaxis(); ax.set_xlabel(r'$\rm Time~since~start~of~each~observation~[days]$'); ax.set_ylabel(r'$\rm Relative~magnitude~+~offset~[mag]$'); ax.minorticks_on(); ax.tick_params(which='both',direction='in',top=True,right=True); ax.tick_params(which='major',length=10,width=1.5); ax.tick_params(which='minor',length=5,width=1); ax.legend(fontsize=14); plt.tight_layout(); plt.savefig(A+'../plots/tyc5333_tess.png',dpi=200)

# folded on the rotation period, each data set shifted so that its own maximum light is at phase 0
fig,ax=plt.subplots(figsize=(13,9))
sets=[]
for s,c,l in (('0006','C0',r'$\rm TESS~2018~December$'),('0032','C2',r'$\rm TESS~2020~November$'),('0098','C3',r'$\rm TESS~2025~December~(last~15~days)$')):
    T,F=S[s,'SAP_FLUX']; y=-2.5*np.log10(F)
    if s=='0098': g=T>T[-1]-15; T,y=T[g],y[g]
    d=np.diff(T); half=T>(T[np.argmax(d)]+1e-6 if d.max()>.5 else np.median(T)); sets.append((*sine(T,y,half),c,l,4))
sets.append((yo_,ao,po,'k',r'$\rm Ours~2026~December~(green)$',7)); x=np.linspace(-.5,1.5,400)
for n,(y,a,p,c,l,ms) in enumerate(sets):
    print(l,'full range of fitted sine %.3f mag, phases covered %.2f'%(2*a,len(set((p*20).astype(int)))/20)); o=.17*n
    for k in (-1,0,1): g=(p+k>=-.5)&(p+k<=1.5); ax.plot(p[g]+k,y[g]+o,'.',color=c,ms=ms,label=l if k==0 else None)
    ax.plot(x,-a*np.cos(2*np.pi*x)+o,color='0.45',lw=1.8,zorder=5)
ax.set_xlim(-.5,1.5); ax.set_ylim(.62,-.17); ax.set_xlabel(r'$\rm Rotation~phase~(period~0.597~days)$'); ax.set_ylabel(r'$\rm Relative~magnitude~+~offset~[mag]$'); ax.minorticks_on(); ax.tick_params(which='both',direction='in',top=True,right=True); ax.tick_params(which='major',length=10,width=1.5); ax.tick_params(which='minor',length=5,width=1); ax.legend(fontsize=14,ncol=2,loc='upper center',markerscale=1.5); plt.tight_layout(); plt.savefig(A+'../plots/tyc5333_folded.png',dpi=200)
