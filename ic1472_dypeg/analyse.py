"""Frame quality and DY Pegasi light curve from photometry.npz. Usage: python3 analyse.py [--radius 5]"""
import argparse,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import astropy.units as u; from astropy.time import Time; from astropy.utils import iers; iers.conf.auto_download=False; iers.conf.auto_max_age=None; iers.conf.iers_degraded_accuracy='warn'
from astropy.coordinates import SkyCoord,EarthLocation,AltAz
p=argparse.ArgumentParser(); p.add_argument('--radius',type=int,default=5); o=p.parse_args()
z=np.load('photometry.npz'); m=list(z['radii']).index(o.radius); F=z['flux'][...,m]; ids=z['ids']; cat=z['cat']; G,BP,RP=cat[:,2:5].T; col=BP-RP; peak=z['peak']
tgt=SkyCoord('23 08 51.2 +17 12 56',unit=('hourangle','deg')); sep=SkyCoord(cat[:,0]*u.deg,cat[:,1]*u.deg).separation(tgt).arcsec; k=sep.argmin(); print('DY Peg',ids[k],'separation %.1f arcsec, G %.2f colour %.2f'%(sep[k],G[k],col[k]),'other stars within 40 arcsec',[(round(sep[i]),round(G[i],1)) for i in np.where(sep<40)[0] if i!=k])
import os as _os,sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); from pipeline.site import LAT,LON,location   # observing site, kept out of git
t=Time(z['date'])+22.5*u.s; loc=location(); hjd=(t.utc+t.light_travel_time(tgt,'heliocentric',location=loc)).jd; aa=tgt.transform_to(AltAz(obstime=t,location=loc)); air=aa.secz.value
mag=-2.5*np.log10(np.where(F>0,F,np.nan)); seen=np.isfinite(mag[:,:,1]); V=G+.02704-.01424*col+.2156*col**2-.01426*col**3
pool=(G<12)&(G>9)&(col>0)&(col<1.1)&(seen.mean(0)>.9)&(np.nanmax(peak,0)<50000); pool[k]=False
loss=np.nanmedian((mag[:,:,1]-np.nanmedian(mag[:10,:,1],0))[:,pool],1); wid=np.nanmedian(z['width'][:,pool],1)*4.138; sky=np.nanmedian(z['sky'][:,:,1],1); P=z['pos']*2; dr=np.nanmedian(P-np.nanmedian(P[:5],0),1)
print('frames',len(t),'solved',z['solved'].sum(),'| peak of DY Peg, max %.0f'%np.nanmax(peak[:,k]),'| altitude %.0f to %.0f'%(aa.alt.deg[0],aa.alt.deg[-1]),'azimuth %.0f to %.0f'%(aa.az.deg[0],aa.az.deg[-1]))
print('PST   stars  dimming  width["]  sky  drift x,y [px]')
for i in list(range(0,len(t),10))+[len(t)-1]: print((t[i]-8*u.hour).iso[11:16],'%5d  %6.3f  %5.1f  %6.0f  %5.1f %5.1f'%(seen[i].sum(),loss[i],wid[i],sky[i],*dr[i]))
gap=np.diff(t.jd)*86400; print('gaps over 60 s:',[((t[i]-8*u.hour).iso[11:19],round(gap[i])) for i in np.where(gap>60)[0]])
fit=np.polyval(np.polyfit(air,loss,1),air); odd=np.where((abs(loss-fit)>.05)|(wid>1.25*np.median(wid)))[0]; print('odd frames:',[(int(i+1),round(float(loss[i]-fit[i]),2),round(float(wid[i]),1)) for i in odd])
ra,de=np.radians(cat[:,:2]).T; dx=np.column_stack([(ra-ra[k])*np.cos(de),de-de[k],col-col[k]]); dx[:,:2]*=50; M=mag[:,:,1]; use=pool.copy(); base=np.nanmedian(M-loss[:,None],0); S=np.zeros_like(M)
for it in range(6):
    for i in range(len(M)):
        g=use&np.isfinite(M[i]); A=np.column_stack([np.ones(g.sum()),dx[g]]); r=(M[i]-base)[g]; w=np.ones(g.sum())
        for _ in range(3): s=np.linalg.lstsq(A*w[:,None],r*w,rcond=None)[0]; e=r-A@s; w=(abs(e)<4*1.4826*np.median(abs(e))).astype(float)
        S[i]=s[0]+dx@s[1:]
    R=M-S; base=np.nanmedian(R,0); rms=1.4826*np.nanmedian(abs(R-base),0); use=pool&(rms<2*np.nanmedian(rms[pool]))
zp=np.median((V-base)[use]); y=R[:,k]+zp; print('comparison stars',use.sum(),'median scatter %.4f, V zero point scatter %.3f'%(np.median(rms[use]),np.std((V-base)[use])))
c=np.where(use)[0]; c=c[np.argmin(abs(G[c]-G[k])+abs(col[c]-col[k]))]; print('check star',ids[c],'G %.2f scatter %.4f'%(G[c],rms[c])); yc=R[:,c]+zp
T0,Pd=2454710.722,.07292611; n=np.arange(np.ceil((hjd[0]-T0)/Pd),(hjd[-1]-T0)/Pd); print('V %.3f to %.3f'%(np.nanmin(y),np.nanmax(y)),'predicted maxima PST',[(Time(x,format='jd')-(hjd[0]-t.utc.jd[0])*u.day-8*u.hour).iso[11:19] for x in T0+n*Pd])
H=(hjd-hjd[0])*24; w=np.array([np.nanmedian(y[max(0,i-2):i+3]) for i in range(len(y))]); cand=[i for i in range(5,len(y)-5) if w[i]==np.nanmin(w[max(0,i-25):i+26]) and w[i]<np.nanmin(y)+.08]
for i in cand:
    g=abs(H-H[i])<.17; q=np.polyfit(H[g]-H[i],y[g],3); r=np.roots(np.polyder(q)); r=r[np.isreal(r)].real; r=r[abs(r)<.17]; r=r[np.polyval(np.polyder(q,2),r)>0]
    if len(r): x=H[i]+r[0]; h=hjd[0]+x/24; E=round((h-T0)/Pd); print('measured maximum HJD %.5f, PST %s, V %.3f, later than predicted by %.1f min'%(h,(t[0]+x*u.hour-8*u.hour).iso[11:19],np.polyval(q,r[0]),(h-T0-E*Pd)*1440))
kn=[l.split('\t') for l in open('vsx.tsv') if l[0]!='#']; amp=[(rms[i],i) for i in np.where(seen.mean(0)>.9)[0]]
from collections import defaultdict
np.savez('lightcurves.npz',ids=ids,cat=cat,R=R+zp,rms=rms,hjd=hjd,peak=np.nanmax(peak,0))
med=lambda g0:np.median([rms[i] for i in np.where((seen.mean(0)>.9)&(abs(G-g0)<.5))[0]])
B=np.nanmean(R[:160].reshape(16,10,-1),1); trend=np.nanmax(B,0)-np.nanmin(B,0)
for i in sorted(np.where((seen.mean(0)>.9)&(np.nanmax(peak,0)<60000)&(G<12.6))[0],key=lambda i:-trend[i]/med(G[i]))[:8]:
    name=[a[0].strip()+' '+a[3].strip()+' '+a[6].strip() for a in kn if len(a)>6 and a[1].strip()[:1].isdigit() and np.hypot((float(a[1])-cat[i,0])*.955,float(a[2])-cat[i,1])*3600<6]; print('varying candidate',ids[i],'G %.2f range of 10-frame means %.3f, typical scatter %.4f'%(G[i],trend[i],med(G[i])),name)
plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20}); plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
f,a=plt.subplots(figsize=(11,7)); a.plot(H,y,'o',color='C3',ms=5,label=r'$\rm DY~Pegasi$'); a.plot(H,yc-np.nanmedian(yc)+np.nanmax(y)+.08,'o',color='C0',ms=4,label=r'$\rm Comparison~star~(shifted)$'); a.invert_yaxis(); a.set_xlabel(r'$\rm Time~since~first~frame~[hours]$'); a.set_ylabel(r'$V~\rm [mag]$'); a.minorticks_on(); a.tick_params(which='both',direction='in',top=True,right=True); a.tick_params(which='major',length=10,width=1.5); a.tick_params(which='minor',length=5,width=1); a.legend(fontsize=14); plt.tight_layout(); plt.savefig('plots/dy_peg_lightcurve.png',dpi=200)
