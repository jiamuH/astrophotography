"""J2308+1745: RGB, B, G, R close-ups with the spectral energy distribution below, same layout as ../quasar_photo/plot_channels.py
Needs quasar_cube.npz from quasar.py. Usage: python3 quasar_sed.py  -> plots/quasar_j2308_sed.png"""
import os,sys,ast,json,io,contextlib,warnings; warnings.filterwarnings('ignore'); import numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits; from astropy.table import Table
here=os.getcwd(); os.chdir('../quasar_photo'); sys.path.insert(0,'.'); import gaia_calibration as sp; resp=json.load(open('sony_imx571_response.json')); os.chdir(here)   # response curves, synthetic photometry
with contextlib.redirect_stdout(io.StringIO()): import quasar as qs
G_,trap,N=sp.GRID,np.trapezoid,qs.N; RA,DE=qs.Q.ra.deg,qs.Q.dec.deg; HW=25; SCALE=4.; AB=3631.; Z=1.165; im=qs.im; BLUE,GREEN,RED='#2f6fe0','#1f9e4a','#d62728'
pix=lambda ra,de:(-(np.asarray(ra)-RA)*np.cos(np.radians(DE))*3600/SCALE+N,(np.asarray(de)-DE)*3600/SCALE+N)
# ---------- calibration: Gaia spectra of field stars through the camera response
t=Table.read('gaia_spectra.csv',format='ascii.csv',comment='#|\t'); ps=Table.read('panstarrs.csv',format='ascii.csv'); pz=np.array([ps[b+'MeanPSFMag'] for b in 'izy'],float).T; x,y=pix(t['ra'],t['dec']); S=[]
for i in np.where((x>15)&(x<2*N-15)&(y>15)&(y<2*N-15))[0]:
    d=np.hypot((ps['raMean']-t['ra'][i])*np.cos(np.radians(DE)),ps['decMean']-t['dec'][i])*3600; j=d.argmin(); near=np.sort(np.hypot(qs.x-x[i],qs.y-y[i]))[1]
    if d[j]<1.5 and (pz[j]>10).all() and near>6 and np.hypot(x[i]-N,y[i]-N)>4: S.append((x[i],y[i],t['phot_g_mean_mag'][i],t['phot_bp_mean_mag'][i]-t['phot_rp_mean_mag'][i],sp.extend(np.arange(4000.,8001.,100.),np.array(ast.literal_eval(t['flux'][i]))*100,pz[j])))
q=Table.read('gaia_quasar_spectrum.csv',format='ascii.csv',comment='#|\t'); gw=np.arange(4000.,8001.,100.); gf=np.array(ast.literal_eval(q['flux'][0]))*100; ge=np.array(ast.literal_eval(q['flux_error'][0]))*100
qfull=sp.extend(gw,gf,[17.477,17.567,17.387]); xs,ys,Gs,cs=np.array([s[:4] for s in S],float).T; star=np.argmin(np.where(np.hypot(qs.x-N,qs.y-N)*4>20,np.hypot(qs.x-N,qs.y-N),99)); sx,sy=qs.x[star],qs.y[star]; phot={}; sn={}
for n,c in (('B',2),('G',1),('R',0)):
    r=sp.response(n,0.); f=np.array([qs.phot(im[c],a,b)[0] for a,b in zip(xs,ys)]); d=np.array([sp.synth(s[4],r) for s in S])+2.5*np.log10(np.where(f>0,f,np.nan)); g=np.isfinite(d)&(Gs<15.5)
    for _ in range(6): m=np.median(d[g]); s=1.4826*np.median(abs(d[g]-m)); g=np.isfinite(d)&(Gs<15.5)&(abs(d-m)<3*s)
    slope=np.polyfit(cs[g],d[g],1)[0]; b=np.array([qs.phot(im[c],*p)[0] for p in qs.spots]); med=np.median(b); sg=1.4826*np.median(abs(b-med)); F=qs.phot(im[c],N,N)[0]-med
    rr=np.hypot(N-sx,N-sy); th=np.arctan2(N-sy,N-sx); ring=np.array([qs.phot(im[c],sx+rr*np.cos(th+a),sy+rr*np.sin(th+a))[0]-med for a in np.linspace(.9,2*np.pi-.9,12)])
    lam=trap(G_*r,G_)/trap(r,G_)/1e4; mag=m-2.5*np.log10(F); err=np.hypot(1.0857*sg/F,s/g.sum()**.5); phot[n]=(lam,mag,err); sn[n]=F/sg
    print('%s: AB magnitude %.2f +/- %.2f, signal to noise %.1f | Gaia spectrum of the quasar predicts %.2f | %d stars, scatter %.3f, slope with colour %+.3f | glare of the star 25 arcsec away %.2f +/- %.2f sigma'%(n,mag,err,F/sg,sp.synth(qfull,r),g.sum(),s,slope,np.median(ring)/sg,ring.std()/sg/12**.5))
# ---------- published photometry (wavelength [micron], magnitude, error, zero point [Jy])
published={'Gaia':('D','#8c564b',[(.5110,17.696,.01,AB*10**(-.4*.0155)),(.6218,17.470,.004,AB*10**(-.4*.1136)),(.7769,17.115,.01,AB*10**(-.4*.3561))]),
 'Pan{-}STARRS':('o','k',[(.4866,17.781,.004,AB),(.6215,17.589,.006,AB),(.7545,17.477,.006,AB),(.8679,17.567,.015,AB),(.9633,17.387,.024,AB)]),
 '2MASS':('s','#7b3fa0',[(1.235,16.264,.102,1594.),(1.662,16.229,.199,1024.),(2.159,15.131,.160,666.7)])}
lamflam=lambda l,mag,zp:zp*10**(-.4*mag)*1e-23*2.998e14/l
# ---------- LAMOST spectrum, multiplied by one constant to match the Gaia spectrum
h=fits.open('lamost_spec-57687-EG231746N163252M01_sp14-016.fits.gz')[0].data; lf,iv,lw=h[0],h[1],h[2]; k=(lw>4100)&(lw<8900)&(iv>0); e=np.arange(4100,8901,25.); j=np.digitize(lw,e)
bl=np.array([lw[k&(j==a)].mean() for a in range(1,len(e))]); bf=np.array([np.average(lf[k&(j==a)],weights=iv[k&(j==a)]) for a in range(1,len(e))]); g=(bl<7900)&((bl<5600)|(bl>6100)); bf*=np.median(np.interp(bl[g],gw,gf)/bf[g])
print('LAMOST divided by Gaia, 4100 to 7900 A:',[round(float(np.median((bf/np.interp(bl,gw,gf))[abs(bl-c)<150])),2) for c in range(4300,7900,400)])
w=(bl>5700)&(bl<6500); print('brightest bins 5700-6500 A:',[(round(float(a)),round(float(b/2799-1),3)) for a,b in sorted(zip(bl[w],bl[w]),key=lambda v:-bf[w][list(bl[w]).index(v[0])])[:4]])
# ---------- figure
plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20}); plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
med=np.median(im,(1,2)); sd=np.array([1.4826*np.median(abs(c-v)) for c,v in zip(im,med)]); z=(im-med[:,None,None])/sd[:,None,None]; st=lambda v:(np.arcsinh((v+2).clip(0)/4)/np.arcsinh(14/2)).clip(0,1)
fig=plt.figure(figsize=(20,14)); gs=fig.add_gridspec(2,4,height_ratios=[1,1.7],left=.075,right=.985,top=.99,bottom=.07,wspace=.03,hspace=.06)
for i,(n,c,col) in enumerate([('RGB',None,'w'),('B',2,'#8fbcff'),('G',1,'#7dea95'),('R',0,'#ff8a8a')]):
    ax=fig.add_subplot(gs[0,i]); ax.imshow(np.moveaxis(st(z),0,-1) if c is None else st(z[c]),cmap=None if c is None else 'gray',vmin=0,vmax=1,interpolation='none',origin='lower')
    for a,b in (([N-7,N-3],[N,N]),([N,N],[N-7,N-3])): ax.plot(a,b,color='red',lw=2.5)
    ax.text(.04,.96,r'$\rm %s$'%n,transform=ax.transAxes,color=col,va='top',fontsize=26)
    if c is None: ax.text(N-2,N-8,r'$\rm J2308{+}1745$',color='red',va='top',ha='center'); ax.text(N-2,N-11.3,r'$z=%.3f$'%Z,color='red',va='top',ha='center'); ax.plot([N-22,N-22+60/SCALE],[N-22]*2,color='w',lw=3); ax.text(N-22+30/SCALE,N-21,r'$\rm 1~arcmin$',color='w',ha='center',va='bottom')
    else: ax.text(.96,.96,r'$\rm S/N=%.1f$'%sn[n],transform=ax.transAxes,color='w',ha='right',va='top')
    ax.set_xlim(N-HW,N+HW); ax.set_ylim(N-HW,N+HW); ax.set_xticks([]); ax.set_yticks([])
bf[((bl>5680)&(bl<5960))|(bl>8000)]=np.nan   # join between the two LAMOST arms, and the noisy red end
ax=fig.add_subplot(gs[1,:]); ax.plot(bl/1e4,bl*bf,color='0.6',lw=1.4,drawstyle='steps-mid',zorder=1,label=r'$\rm LAMOST~spectrum~(scaled~to~Gaia)$')
ax.fill_between(gw/1e4,gw*(gf-ge),gw*(gf+ge),color='#8c564b',alpha=.25,lw=0,zorder=2); ax.plot(gw/1e4,gw*gf,color='#8c564b',lw=2.5,zorder=2,label=r'$\rm Gaia~spectrum$')
for n,(mk,col,pts) in published.items(): p=np.array(pts); v=lamflam(p[:,0],p[:,1],p[:,3]); ax.errorbar(p[:,0],v,yerr=v*p[:,2]/1.0857,fmt=mk,color=col,ms=11,mec='k',capsize=7,elinewidth=2.5,capthick=2.5,label=r'$\rm %s$'%n,zorder=3)
for n,col in (('B',BLUE),('G',GREEN),('R',RED)):
    l,mag,er=phot[n]; v=lamflam(l,mag,AB); ax.plot(l,v,'*',color=col,ms=42,mec='k',mew=1.6,ls='none',zorder=5,label=r'$\rm This~stack~(B,~G,~R)$' if n=='B' else None); ax.errorbar(l,v,yerr=v*er/1.0857,fmt='none',ecolor='k',elinewidth=4,capsize=13,capthick=4,zorder=6)
for n,r in ((r'C~{\scriptstyle III]}',1909),(r'Mg~{\scriptstyle II}',2799),(r'H\beta',4861),(r'H\alpha',6563)):
    a=r*(1+Z)/1e4; ax.axvline(a,color='0.8',lw=1,zorder=0); ax.text(a*1.012,.97,r'$\rm %s$'%n,transform=ax.get_xaxis_transform(),color='0.35',va='top',fontsize=16)
R={c['channel'][0]:(np.array(c['wavelength']['value'])/1e3,np.array(c['values']['value'])) for c in resp}
for n,col in (('B',BLUE),('G',GREEN),('R',RED)):
    a,b=R[n]; o=np.argsort(a); a,b=a[o],b[o].clip(0); ax.fill_between(a,0,.24*b,transform=ax.get_xaxis_transform(),color=col,alpha=.25,lw=0,zorder=0); ax.plot(a,.24*b,transform=ax.get_xaxis_transform(),color=col,lw=2,zorder=2)
ax.text(.72,.10,r'$\rm Camera~response~(IMX571~B,~G,~R)$',transform=ax.get_xaxis_transform(),fontsize=16,color='0.25',va='center')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(.4,2.5); ax.set_ylim(3e-13,4e-12); ax.set_xticks([.4,.5,.6,.7,.8,1,1.5,2,2.5]); ax.set_xticklabels([r'$%s$'%s for s in ('0.4','0.5','0.6','0.7','0.8','1','1.5','2','2.5')]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlabel(r'$\rm Observed~wavelength~[\mu m]$',fontsize=24); ax.set_ylabel(r'$\lambda F_{\lambda}~\rm [erg~s^{-1}~cm^{-2}]$',fontsize=24)
ax.tick_params(which='major',direction='in',top=True,right=True,length=10,width=1.5); ax.tick_params(which='minor',direction='in',top=True,right=True,length=5,width=1); ax.legend(fontsize=14,loc='upper right',markerscale=.6); fig.savefig('plots/quasar_j2308_sed.png',dpi=200); print('saved')
