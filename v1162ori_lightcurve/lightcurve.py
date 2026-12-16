"""Differential light curve of V1162 Ori from photometry.npz -> plots/v1162ori_lightcurve.png, v1162ori_lightcurve.csv
Each frame is calibrated with comparison stars, fitting zero point, colour (extinction) and position gradients.
Usage: python3 lightcurve.py [--night 1|2] [--test] [--radius 4] [--bin 5]   (--night uses the dark and flat corrected photometry)"""
import argparse,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import astropy.units as u
from astropy.time import Time
from astropy.utils import iers; iers.conf.auto_download=False; iers.conf.auto_max_age=None; iers.conf.iers_degraded_accuracy="warn"
from astropy.coordinates import SkyCoord,EarthLocation,AltAz
from scipy.optimize import curve_fit
TARGET,NEIGHBOUR=3016425247889950080,3016425247891965696
p=argparse.ArgumentParser(); p.add_argument('--test',action='store_true'); p.add_argument('--radius',type=int,default=4); p.add_argument('--bin',type=int,default=0); p.add_argument('--night',type=int,default=0,choices=(0,1,2)); o=p.parse_args(); tag='_night%d'%o.night if o.night else ''; o.bin=o.bin or (2 if o.night==2 else 5); EXPOSURE=60 if o.night==2 else 20
z=np.load('photometry%s%s.npz'%(tag,'_test' if o.test else '')); ids=z['ids']; G,BP,RP=z['cat'][:,2:5].T; col=BP-RP; m=list(z['radii']).index(o.radius)
vari=np.zeros(len(ids),bool)
for l in open('gaia_stars.tsv'):
    q=l.split('\t')
    if q[0].strip().isdigit() and q[-1].strip()=='VARIABLE': vari[ids==int(q[0])]=True
V=G+.02704-.01424*col+.2156*col**2-.01426*col**3      # Gaia to Johnson V (Riello et al. 2021)
k=np.where(ids==TARGET)[0][0]; F=z['flux'][...,m]; peak=z['peak']; mag=-2.5*np.log10(np.where(F>0,F,np.nan))
import os as _os,sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); from pipeline.site import LAT,LON,location   # observing site, kept out of git
t=Time(z['date'])+EXPOSURE/2*u.s; loc=location(); sc=SkyCoord(*z['cat'][k,:2],unit='deg')
bjd=(t.tdb+t.light_travel_time(sc,'barycentric',location=loc)).jd; air=sc.transform_to(AltAz(obstime=t,location=loc)).secz.value
# frames: lose everything from the first strong light loss (trees)
pool=(G>8)&(G<11.3)&~vari&(col<1.0)&np.isfinite(mag[:,:,1]).mean(0).__gt__(.9)&(np.nanmax(peak,0)<45000); pool[k]=False
KNOWN_VARIABLE=[l.strip() for l in open('exclude_stars.txt') if l.strip().isdigit()]   # GSC 4778 324
ra,de=np.radians(z['cat'][:,:2]).T; sep=np.degrees(np.hypot((ra[:,None]-ra)*np.cos(de),de[:,None]-de))*3600; np.fill_diagonal(sep,1e9)
pool&=~((sep<45)&(G[None,:]-G[:,None]<3)).any(1); pool&=~np.isin(ids,[int(v) for v in KNOWN_VARIABLE])
first=np.nanmedian(mag[:max(3,len(mag)//20),:,1],0); loss=np.nanmedian((mag[:,:,1]-first)[:,pool],1); spread=1.4826*np.nanmedian(abs((mag[:,:,1]-first)[:,pool]-loss[:,None]),1)
def smooth_ok():
    base=np.poly1d(np.polyfit(air[:int(.85*len(air))],loss[:int(.85*len(air))],1))(air)
    return np.isfinite(loss)&(loss-base<.15)&(spread<3*np.nanmedian(spread))
near=[i for i in np.argsort(np.hypot((ra-ra[k])*np.cos(de[k]),de-de[k])) if pool[i]][:20]
dim=mag[:,near,1]-first[near]-loss[:,None]; blocked=(~(dim<.15)).mean(1)      # fraction of the 20 nearest comparison stars behind trees
ok=smooth_ok()&(blocked<.1); bad=np.where(~ok)[0]; print('comparison candidates',pool.sum(),' frames kept',ok.sum(),'of',len(ok)); print('rejected frames (UTC):',[z['date'][i][11:19] for i in bad[:40]])
check=[i for i in np.where(pool)[0] if abs(G[i]-G[k])<.6]; check=min(check,key=lambda i:abs(col[i]-col[k])+abs(G[i]-G[k])/2); pool[check]=False
xy=z['pos']; ref=np.nanmedian(xy[ok],0); dx=(ref-ref[k])/1000; dc=col-col[k]
def calibrate(ch):
    M=mag[:,:,ch]; use=pool.copy(); zp=np.full(len(M),np.nan); base=np.nanmedian((M-loss[:,None])[ok],0); trend=np.zeros_like(M)
    for it in range(8):
        sig=np.hypot(.006,1/np.sqrt(np.nanmedian(F[ok][:,:,ch],0).clip(1)*(1.5 if ch==1 else .77)))
        for i in np.where(ok)[0]:
            g=use&np.isfinite(M[i]); q0=M[i]-base; g&=abs(q0-np.nanmedian(q0[g]))<.15;   # drop stars behind trees
            A=np.column_stack([np.ones(g.sum()),dx[g],dc[g]]); w=1/sig[g]
            for _ in range(2):
                s=np.linalg.lstsq(A*w[:,None],(M[i]-base)[g]*w,rcond=None)[0]; r=abs((M[i]-base)[g]-A@s)*(1/sig[g]); w=np.where(r<4,1/sig[g],0)
            trend[i]=s[0]+dx@s[1:3]+dc*s[3]
        R=M-trend; base=np.nanmedian(R[ok],0); rms=1.4826*np.nanmedian(abs(R[ok]-base),0); new=pool&(rms<2.2*sig)
        if (new==use).all(): break
        use=new
    return M-trend,use,rms,sig
E=[calibrate(c) for c in range(3)]; R,use,rms,sig=E[1]
print('comparison stars used',use.sum(),' median scatter %.4f mag'%np.median(rms[use])); print('check star',ids[check],'Gaia G %.2f, colour %.2f, scatter %.4f mag'%(G[check],col[check],rms[check]))
off=V-np.nanmedian(R[ok],0); keep=use.copy()
for _ in range(8): c1=np.polyfit(dc[keep],off[keep],1); res=off-np.polyval(c1,dc); keep=use&(abs(res)<max(.03,3*1.4826*np.median(abs(res[keep]))))
res=res[keep]; zpV=c1[1]; print('V zero point scatter between stars %.3f mag from %d stars'%(np.std(res),keep.sum()))
nf=10**(-.4*(V[ids==NEIGHBOUR][0] if (ids==NEIGHBOUR).any() else 12.94)); tot=10**(-.4*(R[:,k]+zpV)); y=-2.5*np.log10(tot-nf); dil=tot/(tot-nf)
yc=R[:,check]+np.polyval(c1,dc[check]); h=(bjd-bjd[0])*24; err=np.full(len(y),rms[check] if not o.test else .01)*dil
T=h[ok]; Y=y[ok]
def model(x,P,c0,c1_,a1,b1,a2,b2,a3,b3):
    w=2*np.pi*x/P; return c0+c1_*(x-1.5)+a1*np.sin(w)+b1*np.cos(w)+a2*np.sin(2*w)+b2*np.cos(2*w)+a3*np.sin(3*w)+b3*np.cos(3*w)
pf,cv=curve_fit(model,T,Y,p0=[1.888,np.mean(Y),0,.05,.05,0,0,0,0]); rr=Y-model(T,*pf)
grid=np.linspace(T[0],T[-1],4000); c=model(grid,*pf); i=np.where((c[1:-1]<c[:-2])&(c[1:-1]<c[2:]))[0]+1
print('period %.4f +/- %.4f h (published 1.8885 h)'%(pf[0],cv[0,0]**.5)); print('peak to peak %.3f mag, residual scatter %.4f mag, V range %.3f to %.3f'%(np.ptp(c),rr.std(),c.min(),c.max()))
print('maximum light at BJD_TDB',[round(float(bjd[0]+grid[j]/24),5) for j in i]); print('airmass %.2f to %.2f'%(air[ok][0],air[ok][-1]))
for ch,name in enumerate(('red','green','blue')):
    q=E[ch][0][ok,k]; a=np.polyfit(model(T,*pf)-c.mean(),q,1)[0]; print('  %s amplitude relative to green model %.2f'%(name,a))
np.savetxt('v1162ori_lightcurve%s%s.csv'%(tag,'_test' if o.test else ''),np.column_stack([bjd[ok],y[ok],err[ok],yc[ok],air[ok]]),delimiter=',',fmt='%.6f',header='BJD_TDB,V_mag,uncertainty,check_star_V_mag,airmass',comments='')
plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20}); plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
def binned(v):
    n=len(v)//o.bin; a=v[:n*o.bin].reshape(n,-1); return a.mean(1),a.std(1,ddof=1)/o.bin**.5
fig,ax=plt.subplots(figsize=(11,7)); shift=c.max()+.06-np.nanmedian(yc[ok])
for v,colr,lab in ((Y,'C3',r'$\rm V1162~Ori$'),(yc[ok]+shift,'C0',r'$\rm Comparison~star~(shifted)$')):
    ax.plot(T,v,'.',color=colr,ms=4,alpha=.3)
    if not o.test: a,e=binned(v); ax.errorbar(binned(T)[0],a,yerr=e,fmt='o',color=colr,ms=6,capsize=3,elinewidth=1.5,label=lab)
ax.plot(grid,c,'k-',lw=2,label=r'$\rm Periodic~fit$'); ax.invert_yaxis(); ax.set_xlabel(r'$\rm Time~since~first~frame~[hours]$'); ax.set_ylabel(r'$V~\rm [mag]$')
ax.minorticks_on(); ax.tick_params(which='both',direction='in',top=True,right=True); ax.tick_params(which='major',length=10,width=1.5); ax.tick_params(which='minor',length=5,width=1); ax.legend(fontsize=14)
out='plots/v1162ori_lightcurve%s%s.png'%(tag,'_test' if o.test else ''); plt.tight_layout(); plt.savefig(out,dpi=200); print('saved',out)
