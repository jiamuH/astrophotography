"""Light curves of OJ 287 and IL Cancri from forced.npz -> plots/oj287_lightcurve.png, plots/il_cnc_lightcurve.png, lightcurves.csv. Option: --group (frames averaged for OJ 287, default 10)"""
import argparse,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import astropy.units as u; from astropy.time import Time; from astropy.utils import iers; iers.conf.auto_download=False; iers.conf.auto_max_age=None; iers.conf.iers_degraded_accuracy='warn'
from astropy.coordinates import SkyCoord,EarthLocation,AltAz
p=argparse.ArgumentParser(); p.add_argument('--group',type=int,default=10); o=p.parse_args()
z=np.load('photometry.npz'); f=np.load('forced.npz'); ids,cat=z['ids'],z['cat']; G,BP,RP,var=cat[:,2:6].T; col=BP-RP; V=G+.02704-.01424*col+.2156*col**2-.01426*col**3; peak=np.nanmax(z['peak'],0)
import os as _os,sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); from pipeline.site import LAT,LON,location   # observing site, kept out of git
OJ,IL=[int(np.where(ids==i)[0][0]) for i in (660820614442429056,660806075976529664)]; loc=location(); t=Time(z['date'])+30*u.s; H=(t.jd-t.jd[0])*24
pst=lambda h:(t[0]+h*u.hour-8*u.hour).iso[11:16]
flux=dict(green=f['flux'][:,:,1],all=f['flux'].sum(2)); noise=dict(green=f['noise'][:,:,1],all=np.sqrt((f['noise']**2).sum(2)))
ra,de=np.radians(cat[:,:2]).T
def calibrate(F,k):
    """Brightness relative to many steady stars; every frame gets its own offset, slope across the frame and colour slope."""
    M=-2.5*np.log10(np.where(F>0,F,np.nan)); dx=np.column_stack([np.ones(len(G)),(ra-ra[k])*np.cos(de)*50,(de-de[k])*50,col-col[k]]); use=(G>9)&(G<12)&(col>.2)&(col<1.6)&(peak<50000)&(np.isfinite(M).mean(0)>.95)&(var==0); use[[OJ,IL]]=False; base=np.nanmedian(M,0)
    for _ in range(6):
        S=np.zeros_like(M)
        for i in range(len(M)):
            g=use&np.isfinite(M[i]); r=(M[i]-base)[g]; w=np.ones(g.sum())
            for _ in range(3): s=np.linalg.lstsq(dx[g]*w[:,None],r*w,rcond=None)[0]; e=r-dx[g]@s; w=(abs(e)<4*1.4826*np.median(abs(e))).astype(float)
            S[i]=dx@s
        R=M-S; base=np.nanmedian(R,0); rms=1.4826*np.nanmedian(abs(R-base),0); use&=rms<2.5*np.nanmedian(rms[use])
    xy=(np.nanmedian(z['pos'],0)-np.nanmedian(z['pos'],0)[k])/1561; dc=col-col[k]; Q=np.column_stack([np.ones(len(G)),dc,dc**2,dc**3,xy,xy**2,xy[:,:1]*xy[:,1:]]); d=V-base; g=use.copy()   # zero point with colour and position terms, outliers rejected
    for _ in range(8): c=np.linalg.lstsq(Q[g],d[g],rcond=None)[0]; res=d-Q@c; g=use&(abs(res)<3.5*1.4826*np.median(abs(res[g])))
    res=res[g]; zp=10**(.4*c[0]); return F*10**(.4*S)/zp,use,rms,np.std(res),np.median(M[:,use]-base[use],1)
ilF,use,rms,zs,loss=calibrate(flux['green'],IL); il=-2.5*np.log10(ilF[:,IL]); print('comparison stars %d, typical scatter %.4f mag, V zero point scatter %.3f'%(use.sum(),np.median(rms[use]),zs))
c=np.where(use|((G<13)&(var==0)&(np.hypot(ra-ra[IL],de-de[IL])<.009)))[0]; c=c[np.argsort(abs(G[c]-G[IL])+.5*abs(col[c]-col[IL]))[0]]; chk=-2.5*np.log10(ilF[:,c]); print('IL Cnc V %.3f to %.3f; check star %d G %.2f scatter %.4f'%(np.nanmin(il),np.nanmax(il),ids[c],G[c],1.4826*np.median(abs(chk-np.median(chk)))))
pos=SkyCoord(133.96456*u.deg,20.0607*u.deg); hjd=(t.utc+t.light_travel_time(pos,'heliocentric',location=loc)).jd; T0,P=2452721.5705,.2676559; ph=((hjd-T0)/P)%1; print('IL Cnc predicted phase %.3f to %.3f (0 and 0.5 = eclipses)'%(ph[0],ph[-1]))
q=np.polyfit(H-H.mean(),il,7); hh=np.linspace(H[0],H[-1],2000); m=np.polyval(q,hh-H.mean()); print('scatter about smooth curve %.4f mag'%(1.4826*np.median(abs(il-np.polyval(q,H-H.mean())))))
for i in range(1,1999):
    if (m[i]-m[i-1])*(m[i+1]-m[i])<0: print('  %s at PST %s, %.2f h, V %.3f, predicted phase %.3f'%('faintest' if m[i]>m[i-1] else 'brightest',pst(hh[i]),hh[i],m[i],((np.interp(hh[i],H,hjd)-T0)/P)%1))
near=abs(H-hh[m.argmax()])<.0
# OJ 287: all three colours together, averaged in groups
ojF,use,rms,zs,_=calibrate(flux['all'],OJ); n=o.group; E=[g for g in np.array_split(np.arange(len(t)),max(1,round(len(t)/n)))]; w=1/(noise['all'][:,OJ]**2); B=lambda k:np.array([np.average(ojF[g,k],weights=w[g]) for g in E])
def err(k): return np.array([np.std(ojF[g,k],ddof=1)/np.sqrt(len(g)) for g in E])
hb=np.array([H[g].mean() for g in E]); b=B(OJ); eb=np.full(len(b),np.sqrt(np.mean(err(OJ)**2))); oj=-2.5*np.log10(b); eo=1.0857*eb/b; mean=-2.5*np.log10(np.average(ojF[:,OJ],weights=w)); em=1.0857*np.std(ojF[:,OJ],ddof=1)/np.sqrt(len(t))/np.mean(ojF[:,OJ]); print('OJ 287: V %.3f +- %.3f (noise only), zero point scatter %.3f, single frame noise %.1f%%, per point %.3f mag'%(mean,em,zs,100*np.std(ojF[:,OJ])/ojF[:,OJ].mean(),eo.mean()))
chi=lambda k:(((B(k)-B(k).mean())/np.sqrt(np.mean(err(k)**2)))**2).sum()
mv=lambda k:-2.5*np.log10(ojF[:,k].mean()) if ojF[:,k].mean()>0 else 99
con=[k for k in np.where((G>13)&(var==0)&np.isfinite(ojF).all(0))[0] if abs(mv(k)-mean)<.35]; dof=len(E)-1; cc=np.array([chi(k) for k in con]); pt=np.array([np.std(-2.5*np.log10(B(k)),ddof=1) for k in con]); so=np.std(oj,ddof=1)
print('OJ 287 points spread %.3f mag, chi2 %.1f for %d; %d steady stars of the same brightness: spread median %.3f (16-84%%: %.3f-%.3f), larger than OJ 287 in %.0f%%; chi2 median %.1f'%(so,chi(OJ),dof,len(con),np.median(pt),*np.percentile(pt,[16,84]),100*(pt>=so).mean(),np.median(cc)))
sl=lambda k:np.polyfit(hb,-2.5*np.log10(B(k)),1)[0]; ss=np.array([sl(k) for k in con]); print('slope OJ 287 %+.3f mag/h; steady stars scatter %.3f mag/h; exceeds OJ in %.0f%%'%(sl(OJ),np.std(ss),100*(abs(ss)>=abs(sl(OJ))).mean()))
k=con[np.argmin([abs(mv(j)-mean)+.3*abs(col[j]-col[OJ])+5*abs(np.hypot(ra[j]-ra[OJ],de[j]-de[OJ])) for j in con])]; print('check star',ids[k],'G %.2f'%G[k]); ck=-2.5*np.log10(B(k))
d=np.hypot((ra-ra[OJ])*np.cos(de),de-de[OJ])*206265; e=np.hypot((ra-ra[IL])*np.cos(de),de-de[IL])*206265; print('neighbours within 40 arcsec: OJ',[(round(d[i]),round(G[i],1)) for i in np.where((d<40)&(d>1))[0]],'IL',[(round(e[i]),round(G[i],1)) for i in np.where((e<40)&(e>1))[0]])
np.savetxt('lightcurves.csv',np.column_stack([t.jd,il,-2.5*np.log10(np.where(ojF[:,OJ]>0,ojF[:,OJ],np.nan))]),delimiter=',',header='JD mid-exposure (UTC),IL Cnc V [mag],OJ 287 V [mag] (single frames)',fmt='%.6f')
plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20}); plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
def finish(a,name,where='best'): a.invert_yaxis(); a.set_xlabel(r'$\rm Time~since~first~frame~[hours]$'); a.set_ylabel(r'$V~\rm [mag]$'); a.minorticks_on(); a.tick_params(which='both',direction='in',top=True,right=True); a.tick_params(which='major',length=10,width=1.5); a.tick_params(which='minor',length=5,width=1); a.legend(fontsize=14,loc=where); plt.tight_layout(); plt.savefig(name,dpi=200); plt.close()
_,a=plt.subplots(figsize=(11,7)); a.plot(H,il,'o',color='C3',ms=5,label=r'$\rm IL~Cancri$'); a.plot(H,chk-np.median(chk)+np.max(il)+.08,'o',color='C0',ms=4,label=r'$\rm Comparison~star~(shifted)$'); finish(a,'plots/il_cnc_lightcurve.png')
_,a=plt.subplots(figsize=(11,7)); s=-2.5*np.log10(np.where(ojF[:,OJ]>0,ojF[:,OJ],np.nan)); a.plot(H,s,'o',color='0.75',ms=4,label=r'$\rm OJ~287,~single~frames$'); a.errorbar(hb,oj,eo,fmt='o',color='C3',ms=8,capsize=4,label=r'$\rm OJ~287,~averages~of~%d~frames$'%n); off=round(float(np.nanmax(s)+.12-ck.mean()),2); a.errorbar(hb,ck+off,1.0857*np.sqrt(np.mean(err(k)**2))/B(k),fmt='s',color='C0',ms=7,capsize=4,label=r'$\rm Steady~star~of~similar~brightness~(shifted)$'); a.set_ylim(top=np.nanmax(ck+off)+.28); finish(a,'plots/oj287_lightcurve.png','lower right')
