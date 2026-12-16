"""Quasar signal-to-noise in the stack, calibrated on Gaia stars, against exposure time; writes close-up figures."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
from stack_frames import FILES, half
GQ,RAD=16.69,2.0
cube=np.load('stack/aligned_cutouts.npy').astype(float); wt=np.load('stack/weights.npy'); ox,oy=np.load('stack/cutout_origin.npy')
w=WCS(fits.getheader(FILES[0]))
ra,de,G=np.array([[float(v) if v.strip() else np.nan for v in l.split('\t')[:3]] for l in open('gaia.tsv') if l[:1].isdigit()]).T
x,y=half(w,ra,de,inv=True); x,y=x-ox,y-oy
def combine(idx):
    q=cube[idx]; W=wt[idx][:,None,None,None]*np.ones_like(q)
    if len(idx)>3:
        med=np.median(q,0); s=1.4826*np.median(abs(q-med),(0,2,3))[None,:,None,None]; W=W*(abs(q-med)<4*np.sqrt(s**2+(.15*med)**2))
    t=W.sum(0); return np.where(t>0,(q*W).sum(0)/np.where(t>0,t,1),np.median(q,0))
full=combine(np.arange(len(cube))); L=full.mean(0)
def cen(a,b,h=3):
    for _ in range(3):
        i,j=int(round(b)),int(round(a)); c=(L[i-h:i+h+1,j-h:j+h+1]).clip(0); Y,X=np.mgrid[i-h:i+h+1,j-h:j+h+1]; a,b=(c*X).sum()/c.sum(),(c*Y).sum()/c.sum()
    return a,b
inside=(x>25)&(x<574)&(y>25)&(y<574); s=inside&(G>11)&(G<14)
d=np.array([cen(a,b) for a,b in zip(x[s],y[s])])-np.column_stack([x[s],y[s]]); sh=np.median(d,0); x+=sh[0]; y+=sh[1]
print('Gaia position shift',sh,'scatter [px]',1.4826*np.median(abs(d-sh),0),'n',s.sum())
Q=np.argmin(np.hypot(ra-55.46321304,de-17.34716435)); qx,qy=x[Q],y[Q]; T=np.argmin(np.where(np.hypot(x-qx,y-qy)<15,G,99))
Yg,Xg=np.indices(L.shape); mask=np.zeros(L.shape,bool)
for a,b,g in zip(x,y,G):
    if -5<a<605 and -5<b<605: mask|=np.hypot(Xg-a,Yg-b)<(3 if g>14 else 5 if g>11 else 8)
def phot(im,a,b,r=RAD):
    i,j=int(round(b)),int(round(a)); S=np.s_[i-15:i+16,j-15:j+16]; R=np.hypot(Xg[S]-a,Yg[S]-b); c=im[S]
    # soft aperture edge
    return (c*(r+.5-R).clip(0,1)).sum()-np.median(c[(R>5)&(R<14)&~mask[S]])*((r+.5-R).clip(0,1)).sum()
D=np.hypot(x[:,None]-x,y[:,None]-y); np.fill_diagonal(D,99); iso=inside&(D.min(1)>8); iso[Q]=False
rng=np.random.default_rng(1); P=[]
while len(P)<2000:
    a,b=rng.uniform(25,574,2)
    if np.hypot(x-a,y-b).min()>7 and np.hypot(a-qx,b-qy)<205: P.append((a,b))   # stay inside the Gaia list (0.25 degrees)
def analyse(im):
    bl=np.array([phot(im,a,b) for a,b in P]); m=np.median(bl); sg=1.4826*np.median(abs(bl-m)); F=np.array([phot(im,a,b) if k else np.nan for a,b,k in zip(x,y,inside)])-m
    k=iso&(G>14)&(G<17.5); zp=np.median(F[k]*10**(.4*(G[k]-GQ))); return F,sg,zp,bl-m
F,sg,zp,bl=analyse(L); n=np.arange(1,15)
print('STACK quasar S/N %.1f; typical star of same G %.1f; G from flux %.2f; blank spots as bright %d of %d'%(F[Q]/sg,zp/sg,GQ-2.5*np.log10(F[Q]/zp),(bl>=F[Q]).sum(),len(bl)))
print('5 sigma limit G=%.2f'%(GQ+2.5*np.log10(zp/sg/5)))
k=iso&(G>16.2)&(G<17.2); print('similar stars: n %d, scatter of flux about Gaia %.2f'%(k.sum(),1.4826*np.median(abs(F[k]*10**(.4*(G[k]-GQ))/zp-np.median(F[k]*10**(.4*(G[k]-GQ))/zp)))))
for nm,idx in (('odd frames',np.arange(0,14,2)),('even frames',np.arange(1,14,2))): f,s_,z,_=analyse(combine(idx).mean(0)); print(nm,'S/N %.1f'%(f[Q]/s_))
for c,nm in enumerate('RGB'): f,s_,z,_=analyse(full[c]); print('channel',nm,'quasar S/N %.1f, same-G star %.1f'%(f[Q]/s_,z/s_))
rr=np.hypot(x[Q]-x[T],y[Q]-y[T]); th=np.arctan2(y[Q]-y[T],x[Q]-x[T]); ring=[phot(L,x[T]+rr*np.cos(th+t),y[T]+rr*np.sin(th+t)) for t in np.linspace(.6,2*np.pi-.6,16)]
print('same distance around TYC 1239-50-1, S/N:',np.round(np.array(ring)/sg,1))
print('quasar centroid offset from catalogue position [px]',np.array(cen(qx,qy,2))-[qx,qy])
curve=np.array([(lambda r:(r[0][Q]/r[1],r[2]/r[1]))(analyse(combine(np.arange(m)).mean(0))) for m in n])
for m,c in zip(n,curve): print('%3d min: quasar %.1f  same-G star %.1f'%(5*m,*c))
plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20}); plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
fig,ax=plt.subplots(figsize=(9,7)); t=5*n; ax.plot(t,curve[:,1],'s',color='0.4',ms=8,label=r'$\rm Typical~star~of~{\it G}=16.7$'); ax.plot(t,curve[:,0],'*',color='red',mec='k',ms=18,label=r'$\rm J0341{+}1720$')
ax.plot(t,curve[0,1]*np.sqrt(n),color='C0',lw=2,label=r'$\rm Square~root~of~time$'); ax.axhline(5,color='k',ls='--',lw=1.5); ax.set_xlabel(r'$\rm Total~exposure~[min]$'); ax.set_ylabel(r'$\rm Signal\text{-}to\text{-}noise~ratio$'); ax.set_ylim(0)
ax.minorticks_on(); ax.tick_params(which='major',direction='in',top=True,right=True,length=8,width=1.5); ax.tick_params(which='minor',direction='in',top=True,right=True,length=4,width=1); ax.legend(fontsize=14); fig.tight_layout(); fig.savefig('plots/stack_snr_vs_time.png',dpi=200); plt.close()
def picture(im,name,label):
    z=im.copy(); sd=[1.4826*np.median(abs(L2-np.median(L2))) for L2 in full]; ref=np.median(full,(1,2))
    rgb=np.stack([np.arcsinh(((z[c]-ref[c])/sd[c]+2).clip(0)/4)/np.arcsinh(14) for c in range(3)],-1).clip(0,1)
    fig=plt.figure(figsize=(9,9)); ax=fig.add_axes([0,0,1,1]); ax.imshow(rgb,interpolation='none'); ax.axis('off')
    ax.plot([qx+4,qx+10],[qy,qy],'r',lw=2.5); ax.plot([qx,qx],[qy+4,qy+10],'r',lw=2.5); ax.text(qx+11,qy,r'$\rm J0341{+}1720$',color='red',va='center'); ax.text(qx-42,qy-41,r'$\rm %s$'%label,color='w',va='top')
    ax.set_xlim(qx-45,qx+45); ax.set_ylim(qy+45,qy-45); fig.savefig('plots/'+name,dpi=110); plt.close()
picture(cube[0],'quasar_single_5min.png','5~min'); picture(full,'quasar_stack_70min.png','70~min')
