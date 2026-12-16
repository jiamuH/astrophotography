"""OJ 287: RGB, B, G, R close-ups with the spectral energy distribution below, same layout as ../ic1472_dypeg/quasar_sed.py
Needs photometry.npz, forced.npz (measure.py, measure_forced.py) and fetch_sed_data.py. Usage: python3 oj287_sed.py [--redo] [--gaia] -> plots/oj287_sed.png (Steward and SDSS spectra; with --gaia the low-resolution Gaia spectrum instead -> plots/oj287_sed_gaia.png)"""
import os,sys,ast,json,io,contextlib,warnings; warnings.filterwarnings('ignore'); import numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits; from astropy.table import Table; from astropy.wcs import WCS; from scipy.ndimage import map_coordinates
here=os.getcwd(); REDO='--redo' in sys.argv; GAIA='--gaia' in sys.argv; sys.argv=sys.argv[:1]; sys.path.insert(0,'../v1162ori_lightcurve'); from photometry import calibration
os.chdir('../quasar_photo'); sys.path.insert(0,'.'); import gaia_calibration as sp; resp=json.load(open('sony_imx571_response.json')); os.chdir(here)
G_,trap=sp.GRID,np.trapezoid; RA,DE=133.70364551933602,20.108511303171664; ID=660820614442429056; N=40; HW=25; SCALE=4.; AB=3631.; Z=.306; BLUE,GREEN,RED='#2f6fe0','#1f9e4a','#d62728'
z=np.load('photometry.npz'); f=np.load('forced.npz'); ids,cat=z['ids'],z['cat']; col=cat[:,3]-cat[:,4]; peak=np.nanmax(z['peak'],0); OJ=int(np.where(ids==ID)[0][0]); NF=len(z['files'])
# ---------- stacked cut-outs, 4 arcsec pixels, north up and east left
if REDO or not os.path.exists('oj287_stack.npy'):
    gy,gx=np.mgrid[-N:N+1,-N:N+1]*SCALE/3600; sr,sd=RA-gx/np.cos(np.radians(DE)),DE+gy; cube=np.zeros((NF,3,2*N+1,2*N+1),'f4'); near=np.hypot((cat[:,0]-RA)*.94,cat[:,1]-DE)<.45
    for n,p in enumerate(z['files']):
        d,h=fits.getdata(p,header=True); dark,flat,_=calibration(2); w=WCS(h if 'CRVAL1' in h else fits.getheader(z['files'][0])); X,Y=w.all_world2pix(sr,sd,0); sx,sy=w.all_world2pix(cat[:,0],cat[:,1],0,quiet=True); off=np.nanmedian(z['pos'][n][near]-np.column_stack([(sx-.5)/2,(sy-.5)/2])[near],0)
        y0,x0=int(Y.min())//2*2-8,int(X.min())//2*2-8; s=(slice(y0,y0+(int(Y.max())+10-y0)//2*2),slice(x0,x0+(int(X.max())+10-x0)//2*2)); d=(d[s].astype('f4')-dark[s])/flat[s]; cells=(d[::2,::2],(d[::2,1::2]+d[1::2,::2])/2,d[1::2,1::2]); cx,cy=(X-.5)/2+off[0]-x0/2,(Y-.5)/2+off[1]-y0/2
        for q,e in enumerate((.25,0,-.25)): t=map_coordinates(cells[q],[cy+e,cx+e],order=1); cube[n,q]=t-np.median(t)
    m=np.median(cube,0); s=1.4826*np.median(abs(cube-m),0); np.save('oj287_stack.npy',np.nanmean(np.where(abs(cube-m)<3.5*s,cube,np.nan),0))
im=np.load('oj287_stack.npy')
# ---------- calibration: Gaia spectra of field stars through the camera response
t=Table.read('gaia_spectra.csv',format='ascii.csv',comment='#|\t'); ps=Table.read('panstarrs.csv',format='ascii.csv'); pz=np.array([ps[b+'MeanPSFMag'] for b in 'izy'],float).T; gw=np.arange(4000.,8001.,100.); S=[]; F=f['flux']
for i in range(len(t)):
    d=np.hypot((ps['raMean']-t['ra'][i])*np.cos(np.radians(DE)),ps['decMean']-t['dec'][i])*3600; j=d.argmin(); k=np.where(ids==t['source_id'][i])[0]
    if not len(k) or d[j]>1.5 or not (pz[j]>10).all(): continue
    k=k[0]; s=np.sort(np.hypot((cat[:,0]-cat[k,0])*.94,cat[:,1]-cat[k,1]))[1]*3600
    if k==OJ or s<30 or peak[k]>50000 or not np.isfinite(F[:,k]).all() or (F[:,k]<=0).any(): continue
    S.append((k,sp.extend(gw,np.array(ast.literal_eval(t['flux'][i]))*100,pz[j])))
K=np.array([s[0] for s in S]); scale=F[:,K]/np.median(F[:,K],0); scale=np.median(scale[:,cat[K,2]<14],1); Fn=F/scale[:,None,:]; mean=Fn.mean(0); xy=np.nanmedian(z['pos'],0); xy=(xy-xy[OJ])/1561
i=np.where(t['source_id']==ID)[0][0]; gf=np.array(ast.literal_eval(t['flux'][i]))*100; ge=np.array(ast.literal_eval(t['flux_error'][i]))*100; jp=np.argmin(np.hypot(ps['raMean']-RA,ps['decMean']-DE)); qfull=sp.extend(gw,gf,pz[jp]); phot={}; sn={}
for n,c in (('B',2),('G',1),('R',0)):
    r=sp.response(n,0.); d=np.array([sp.synth(s[1],r) for s in S])+2.5*np.log10(mean[K,c]); dc=col[K]-col[OJ]; A=np.column_stack([np.ones(len(K)),dc,xy[K]]); g=np.isfinite(d)&(abs(dc)<.7)
    for _ in range(8): p=np.linalg.lstsq(A[g],d[g],rcond=None)[0]; q=d-A@p; s=1.4826*np.median(abs(q[g])); g=np.isfinite(d)&(abs(dc)<.7)&(abs(q)<3*s)
    v=Fn[:,OJ,c]; e=v.std(ddof=1)/np.sqrt(NF); lam=trap(G_*r,G_)/trap(r,G_)/1e4; mag=p[0]-2.5*np.log10(v.mean()); err=np.hypot(1.0857*e/v.mean(),s/g.sum()**.5); phot[n]=(lam,mag,err); sn[n]=v.mean()/e
    k=[a for a in np.where(abs(cat[:,2]-15.1)<.3)[0] if a!=OJ and np.isfinite(Fn[:,a]).all()]; print('%s: AB %.3f +- %.3f, signal to noise %.0f | archive Gaia spectrum gives %.2f, so tonight %+.2f mag | %d stars, scatter %.3f, colour slope %+.3f'%(n,mag,err,sn[n],sp.synth(qfull,r),mag-sp.synth(qfull,r),g.sum(),s,p[1]))
tm=open('twomass.csv').read().splitlines()[1].split(','); tm=[float(v) for v in tm[2:8]]; pb=[(float(ps[b+'MeanPSFMag'][jp]),float(ps[b+'MeanPSFMagErr'][jp])) for b in 'grizy']; gm=cat[OJ]
published={'Gaia':('D','#8c564b',[(.5110,gm[3],.02,AB*10**(-.4*.0155)),(.6218,gm[2],.01,AB*10**(-.4*.1136)),(.7769,gm[4],.02,AB*10**(-.4*.3561))]),
 'Pan{-}STARRS':('o','k',[(l,*m,AB) for l,m in zip((.4866,.6215,.7545,.8679,.9633),pb)]),'2MASS':('s','#7b3fa0',[(1.235,tm[0],tm[1],1594.),(1.662,tm[2],tm[3],1024.),(2.159,tm[4],tm[5],666.7)])}
lamflam=lambda l,mag,zp:zp*10**(-.4*mag)*1e-23*2.998e14/l; print({n:[(round(p[0],2),round(p[1],2)) for p in v[2]] for n,v in published.items()})
# ---------- better spectra: Steward nights on which OJ 287 was as bright as in our stack, and SDSS. None of them is rescaled to our points.
from read_spectra import steward,sdss
sw,sF,sV,sD=steward(); Vnow=-2.5*np.log10(np.mean(10**(-.4*np.array([phot['G'][1]])))); ok=np.isfinite(sF).all(1); syn=lambda q,n: sp.synth(np.interp(G_,sw,q,left=q[:10].mean(),right=q[-10:].mean()),sp.response(n,0.)); sG=np.array([syn(q,'G') for q in sF]); o=np.where(ok)[0]; o=o[np.argsort(abs(sG[o]-Vnow))[:10]]; match=np.median(sF[o],0); spread=np.percentile(sF[o],[16,84],0)
print('Steward nights (yymmdd, V):',[(str(sD[i]),round(float(sV[i]),2)) for i in sorted(o)]); print('camera magnitudes: ours, and each night through the same response (median, scatter):',{n:(round(float(phot[n][1]),3),round(float(np.median([syn(sF[i],n) for i in o])),3),round(float(np.std([syn(sF[i],n) for i in o])),3)) for n in 'BGR'}); print('faintest Steward V',np.sort(sV)[-6:].round(2),sD[np.argsort(sV)[-6:]])
xw,xf,xi=sdss(); e=np.arange(3850,9201,10.); j=np.digitize(xw,e); xb=np.array([xw[j==a].mean() for a in range(1,len(e))]); xf=np.array([np.average(xf[j==a],weights=xi[j==a]) for a in range(1,len(e))])
# ---------- figure
plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20}); plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
med=np.median(im,(1,2)); sd=np.array([1.4826*np.median(abs(c-v)) for c,v in zip(im,med)]); y=(im-med[:,None,None])/sd[:,None,None]; st=lambda v:(np.arcsinh((v+2).clip(0)/4)/np.arcsinh(60/2)).clip(0,1)
fig=plt.figure(figsize=(20,14)); gs=fig.add_gridspec(2,4,height_ratios=[1,1.7],left=.075,right=.985,top=.99,bottom=.07,wspace=.03,hspace=.06)
for i,(n,c,co) in enumerate([('RGB',None,'w'),('B',2,'#8fbcff'),('G',1,'#7dea95'),('R',0,'#ff8a8a')]):
    ax=fig.add_subplot(gs[0,i]); ax.imshow(np.moveaxis(st(y),0,-1) if c is None else st(y[c]),cmap=None if c is None else 'gray',vmin=0,vmax=1,interpolation='none',origin='lower')
    for a,b in (([N-8,N-4],[N,N]),([N,N],[N-8,N-4])): ax.plot(a,b,color='red',lw=2.5)
    ax.text(.04,.96,r'$\rm %s$'%n,transform=ax.transAxes,color=co,va='top',fontsize=26)
    if c is None: ax.text(.96,.96,r'$\rm %d~min$'%NF,transform=ax.transAxes,color='w',ha='right',va='top'); ax.text(N,N-9,r'$\rm OJ~287$',color='red',va='top',ha='center'); ax.text(N,N-12.3,r'$z=%.3f$'%Z,color='red',va='top',ha='center'); ax.plot([N-22,N-22+60/SCALE],[N-22]*2,color='w',lw=3); ax.text(N-22+30/SCALE,N-21,r'$\rm 1~arcmin$',color='w',ha='center',va='bottom')
    else: ax.text(.96,.96,r'$\rm S/N=%.0f$'%sn[n],transform=ax.transAxes,color='w',ha='right',va='top')
    ax.set_xlim(N-HW,N+HW); ax.set_ylim(N-HW,N+HW); ax.set_xticks([]); ax.set_yticks([])
ax=fig.add_subplot(gs[1,:])
if not GAIA:
    ax.plot(xb/1e4,xb*xf,color='#e08a00',lw=1.6,zorder=2,label=r'$\rm SDSS~spectrum,~December~2005~(outburst)$'); ax.fill_between(sw/1e4,sw*spread[0],sw*spread[1],color='0.45',alpha=.3,lw=0,zorder=1); ax.plot(sw/1e4,sw*match,color='0.25',lw=1.6,zorder=2,label=r'$\rm Steward~spectrum,~10~nights~at~the~same~brightness~(2009{-}2015)$')
else: ax.fill_between(gw/1e4,gw*(gf-ge),gw*(gf+ge),color='#8c564b',alpha=.25,lw=0,zorder=2); ax.plot(gw/1e4,gw*gf,color='#8c564b',lw=2.5,zorder=2,label=r'$\rm Gaia~spectrum~(average~of~2014{-}2017)$')
for n,(mk,co,pts) in published.items(): p=np.array(pts); v=lamflam(p[:,0],p[:,1],p[:,3]); ax.errorbar(p[:,0],v,yerr=v*p[:,2]/1.0857,fmt=mk,color=co,ms=11,mec='k',capsize=7,elinewidth=2.5,capthick=2.5,label=r'$\rm %s$'%n,zorder=3)
for n,co in (('B',BLUE),('G',GREEN),('R',RED)):
    l,mag,er=phot[n]; v=lamflam(l,mag,AB); ax.plot(l,v,'*',color=co,ms=42,mec='k',mew=1.6,ls='none',zorder=5,label=r'$\rm This~stack,~13~December~2026~(B,~G,~R)$' if n=='B' else None); ax.errorbar(l,v,yerr=v*er/1.0857,fmt='none',ecolor='k',elinewidth=4,capsize=13,capthick=4,zorder=6)
for n,r in ((r'H\beta',4861),(r'H\alpha',6563)): a=r*(1+Z)/1e4; ax.axvline(a,color='0.8',lw=1,zorder=0); ax.text(a*1.012,.97,r'$\rm %s$'%n,transform=ax.get_xaxis_transform(),color='0.35',va='top',fontsize=16)
R={c['channel'][0]:(np.array(c['wavelength']['value'])/1e3,np.array(c['values']['value'])) for c in resp}
for n,co in (('B',BLUE),('G',GREEN),('R',RED)): a,b=R[n]; o=np.argsort(a); a,b=a[o],b[o].clip(0); ax.fill_between(a,0,.24*b,transform=ax.get_xaxis_transform(),color=co,alpha=.25,lw=0,zorder=0); ax.plot(a,.24*b,transform=ax.get_xaxis_transform(),color=co,lw=2,zorder=2)
ax.text(.72,.10,r'$\rm Camera~response~(IMX571~B,~G,~R)$',transform=ax.get_xaxis_transform(),fontsize=16,color='0.25',va='center')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(.4,2.5); ax.set_ylim(5e-12,9e-11 if GAIA else 2.4e-10); ax.set_xticks([.4,.5,.6,.7,.8,1,1.5,2,2.5]); ax.set_xticklabels([r'$%s$'%s for s in ('0.4','0.5','0.6','0.7','0.8','1','1.5','2','2.5')]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlabel(r'$\rm Observed~wavelength~[\mu m]$',fontsize=24); ax.set_ylabel(r'$\lambda F_{\lambda}~\rm [erg~s^{-1}~cm^{-2}]$',fontsize=24)
ax.tick_params(which='major',direction='in',top=True,right=True,length=10,width=1.5); ax.tick_params(which='minor',direction='in',top=True,right=True,length=5,width=1); ax.legend(fontsize=14,loc='upper right',markerscale=.6); fig.savefig('plots/oj287_sed%s.png'%('_gaia' if GAIA else ''),dpi=200); print('saved')
