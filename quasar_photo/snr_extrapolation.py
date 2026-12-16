"""Measure star signal-to-noise against Gaia magnitude, fit it, and extrapolate to the quasar."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image
T0,GQ=5.0,16.69
w=WCS(fits.getheader('IMG_3955.wcs'),naxis=2)
rgb=np.array(Image.open('/Users/jiamuh/Downloads/IMG_3955.JPG').convert('RGB')).astype(float)
rows=[l.split('\t') for l in open('gaia.tsv') if l[:1].isdigit()]
ra,de,G=np.array([[float(v) if v.strip() else np.nan for v in r[:3]] for r in rows]).T
x,y=w.all_world2pix(ra,de,0); x-=.219; y+=.137       # local shift measured in measure_quasar.py
qx,qy=1559.15,1049.05; sep=np.hypot(x-qx,y-qy); Q=sep.argmin()
D=np.hypot(x[:,None]-x,y[:,None]-y); np.fill_diagonal(D,99); iso=(D.min(1)>8); iso[Q]=False
def phot(im,a,b,r):
    i,j=int(round(b)),int(round(a)); c=im[i-15:i+16,j-15:j+16]; Y,X=np.mgrid[i-15:i+16,j-15:j+16]; R=np.hypot(X-a,Y-b)
    return (c[R<=r]-np.median(c[(R>7)&(R<14)])).sum()
rng=np.random.default_rng(1); P=[]
while len(P)<2000:
    a,b=qx+rng.uniform(-210,210),qy+rng.uniform(-210,210)
    if np.hypot(x-a,y-b).min()>8: P.append((a,b))
def snr(im,r):
    bl=np.array([phot(im,a,b,r) for a,b in P]); m=np.median(bl); s=1.4826*np.median(abs(bl-m))
    return np.array([(phot(im,a,b,r)-m)/s for a,b in zip(x,y)])
lin=10**(-.4*(G-GQ))
def fit(sn,lo,hi):       # S/N = A * flux, robust, A = S/N of a star as bright as the quasar
    k=iso&(G>lo)&(G<hi); good=np.ones(k.sum(),bool); f,s=lin[k],sn[k]
    def sol(f,s):
        sig2=1+(.15*s.clip(0))**2; return (f*s/sig2).sum()/(f*f/sig2).sum()
    for _ in range(5):
        A=sol(f[good],s[good]); sc=np.sqrt(1+(.15*A*f)**2); good=abs(s-A*f)<3*sc*1.2
    f,s=f[good],s[good]; B=[sol(f[i],s[i]) for i in rng.integers(0,len(f),(1000,len(f)))]
    return A,np.std(B),good.sum()
best={}
for name,im in {'mean of R,G,B':rgb.mean(2),'mean of R,G':rgb[...,:2].mean(2),'R':rgb[...,0],'G':rgb[...,1],'B':rgb[...,2]}.items():
    for r in (1.5,2,2.5,3):
        sn=snr(im,r); A,e,n=fit(sn,15,18.5); best[name,r]=(A,e,sn)
        print('%-14s radius %.1f px: S/N at G=16.69 = %.2f +/- %.2f (n=%d), quasar itself %.2f, time to 5 sigma %.0f min'%(name,r,A,e,n,sn[Q],T0*(5/A)**2))
A,e,sn=best['mean of R,G,B',2.0]
for lo,hi in ((14.5,16.5),(15,17),(15.5,18.5),(16,18.5)): print('fit range',lo,hi,'%.2f +/- %.2f n=%d'%fit(sn,lo,hi))
plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20})
plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
fig,ax=plt.subplots(figsize=(9,7)); ax.plot(G[iso],sn[iso],'o',ms=4,color='0.65',label=r'$\rm Isolated~Gaia~stars$')
b=np.arange(13,18.5,.5); md=[[g+.25,np.median(sn[k]),1.2533*sn[k].std()/np.sqrt(k.sum())] for g in b for k in [iso&(G>=g)&(G<g+.5)] if k.sum()>3]
md=np.array(md).T; ax.errorbar(*md,fmt='s',color='k',ms=8,capsize=3,label=r'$\rm Median~per~0.5~mag$')
g=np.linspace(13,18.5,200)
for t,c in ((5,'C0'),(T0*(5/A)**2,'C3')): ax.plot(g,A*10**(-.4*(g-GQ))*np.sqrt(t/T0),color=c,lw=2.5,label=r'$\rm %.0f~min%s$'%(t,'~(fit)' if t==5 else '~(extrapolated)'))
ax.plot(GQ,sn[Q],'*',color='red',ms=20,mec='k',label=r'$\rm J0341{+}1720~measured$'); ax.axhline(5,color='k',ls='--',lw=1.5); ax.axvline(GQ,color='red',ls=':',lw=1.5)
ax.set_yscale('log'); ax.set_xlim(18.5,13); ax.set_ylim(.2,100); ax.set_xlabel(r'$\rm Gaia~{\it G}~[mag]$'); ax.set_ylabel(r'$\rm Signal{-}to{-}noise~ratio$')
ax.minorticks_on(); ax.tick_params(which='major',direction='in',top=True,right=True,length=8,width=1.5); ax.tick_params(which='minor',direction='in',top=True,right=True,length=4,width=1)
ax.legend(fontsize=14,loc='upper left'); fig.tight_layout(); fig.savefig('plots/snr_vs_magnitude.png',dpi=200)
