"""Change in brightness of TYC 5333-24-1 between the two nights: light curves (nights tied by comparison stars) and, separately, the stacked images."""
import numpy as np; from astropy.io import fits; from astropy.wcs import WCS
a,b=[np.load('field_variables_night%d.npz'%i) for i in (1,2)]; S=3016449200924716032; j=np.where(a['ids']==S)[0][0]; G=np.load('photometry_night1.npz')['cat'][:,2]; col=a['col']
d=b['med']-a['med']; A=np.column_stack([np.ones(len(d)),col-.8,a['pos']-a['pos'].mean(0)]); u=a['use']&b['use']&np.isfinite(d)&(np.arange(len(d))!=j); g=u.copy()
for _ in range(6): c=np.linalg.lstsq(A[g],d[g],rcond=None)[0]; r=d-A@c; g=u&(abs(r)<3*1.4826*np.median(abs(r[g])))
sim=np.isfinite(r)&(abs(G-G[j])<.5)&(col<1.6)&(np.arange(len(d))!=j); s=1.4826*np.median(abs(r[sim]-np.median(r[sim]))); print('light curves: night 2 minus night 1 %+.4f mag; %d similar stars: median %+.4f, scatter %.4f, changed as much: %d'%(r[j],sim.sum(),np.median(r[sim]),s,(abs(r[sim])>=abs(r[j])).sum()))
P='../ngc1999/'; I=[fits.getdata(P+f) for f in ('ngc1999_newflat.fits','ngc1999_night2.fits')]; w=WCS(fits.getheader(P+'ngc1999_newflat.fits'),naxis=2); x,y=w.all_world2pix(a['pos'][:,0],a['pos'][:,1],0); x=x+5
def ap(q,i):
    k,l=int(round(y[i])),int(round(x[i])); e=q[1][k-8:k+9,l-8:l+9]; m,n=np.unravel_index(np.nanargmax(e),e.shape); k+=m-8; l+=n-8; Y,X=np.mgrid[-25:26,-25:26]; R=np.hypot(X,Y); return np.array([np.nansum(v[R<9])-np.nanmedian(v[(R>16)&(R<24)])*(R<9).sum() for v in q[:,k-25:k+26,l-25:l+26]])
near=[i for i in np.argsort(np.hypot(x-x[j],y-y[j])) if abs(G[i]-G[j])<.8 and 60<x[i]<6180 and 60<y[i]<4110 and i!=j][:30]; D=lambda i:-2.5*np.log10(ap(I[1],i)/ap(I[0],i)); q=np.array([D(i) for i in near]); m=np.median(q,0); print('stacked images: red %+.4f green %+.4f blue %+.4f mag against 30 nearby stars, whose scatter is %.4f %.4f %.4f'%(*(D(j)-m),*(1.4826*np.median(abs(q-m),0))))
for i in np.where(sim&(abs(r)>=.8*abs(r[j])))[0]: print('other star that changed as much:',a['ids'][i],'G %.2f colour %.2f change %+.3f, RA %.4f Dec %.4f'%(G[i],col[i],r[i],*a['pos'][i]))
q=np.hypot((a['pos'][:,0]-a['pos'][j,0])*np.cos(np.radians(7.5)),a['pos'][:,1]-a['pos'][j,1])*3600; print('Gaia stars (G<12.5) within 60 arcsec:',[(round(float(q[i])),round(float(G[i]),1)) for i in np.argsort(q)[1:4] if q[i]<60])
near_v=[l.split('\t')[:5] for l in open('vsx.tsv') if l.count('\t')>4 and l.split('\t')[1].strip().replace('.','').isdigit() and np.hypot(float(l.split('\t')[1])-a['pos'][j,0],float(l.split('\t')[2])-a['pos'][j,1])<30/3600]; print('in the variable star index within 30 arcsec:',near_v)
# plot: target and a similar star close by, both nights on the shared scale
import subprocess,sys,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
near=[i for i in near if sim[i] and a['use'][i] and b['use'][i]]; ref_=near[0]; code="import sys,numpy as np; n,J=sys.argv[1],[int(v) for v in sys.argv[2:4]]; sys.argv=['x','--night',n]\nfrom lightcurve import *\nR=E[1][0][ok]; np.savez('fader_night'+n+'.npz',t=T,y=R[:,J],bjd0=bjd[0])"
for n in '12': subprocess.run([sys.executable,'-W','ignore','-c',code,n,str(j),str(ref_)],check=True,capture_output=True)
F=[np.load('fader_night%d.npz'%n) for n in (1,2)]; D0=(F[1]['bjd0']-F[0]['bjd0'])*24; t_=A@c
plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20}); plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
fig,ax=plt.subplots(figsize=(13,7)); cut=D0-3.5; mid=3.25
for k_,(s_,cl,lab,off) in enumerate(((j,'C3',r'$\rm TYC~5333{-}24{-}1$',0),(ref_,'0.35',r'$\rm Comparison~star~nearby$',.14))):
    z0=np.nanmedian(F[0]['y'][:,k_])
    for n,(f,nb) in enumerate(zip(F,(10,4))):
        y_=f['y'][:,k_]-(t_[s_] if n else 0)-z0; md=np.nanmedian(y_); y_=np.where(abs(y_-md)<5*1.4826*np.nanmedian(abs(y_-md)),y_,np.nan); K=len(y_)//nb; B=y_[:K*nb].reshape(K,nb); tt=f['t'][:K*nb].reshape(K,nb).mean(1)+(D0-cut if n else 0); e=np.nanmedian(np.nanstd(B,1,ddof=1))/nb**.5
        ax.errorbar(tt,np.nanmean(B,1)+off,yerr=e,fmt='o',color=cl,ms=6,capsize=4,elinewidth=1.8,label=lab if n==0 else None)
for v in (-.04,.04):
    for h in (0,1): ax.plot([mid+v-.03,mid+v+.03],[h-.015,h+.015],transform=ax.get_xaxis_transform(),color='k',lw=2,clip_on=False)
X=np.concatenate([np.arange(0,3.01,.5),np.arange(24,27.01,.5)]); ax.axvline(mid,color='0.6',lw=1.5,ls=':'); ax.set_xticks(np.where(X>12,X-cut,X)); ax.set_xticklabels([r'$%g$'%v for v in X]); mi=np.concatenate([np.arange(0,3.05,.1),np.arange(23.9,27.05,.1)]); ax.set_xticks(np.where(mi>12,mi-cut,mi),minor=True); ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator())
ax.invert_yaxis(); ax.set_xlim(-.15,27.15-cut); ax.set_xlabel(r'$\rm Time~since~first~frame~of~12~December~[hours]$'); ax.set_ylabel(r'$\rm Relative~magnitude~[mag]$'); ax.tick_params(which='both',direction='in',top=True,right=True); ax.tick_params(which='major',length=10,width=1.5); ax.tick_params(which='minor',length=5,width=1); ax.legend(fontsize=14); plt.tight_layout(); plt.savefig('plots/tyc5333_both_nights.png',dpi=200); print('saved plots/tyc5333_both_nights.png')
