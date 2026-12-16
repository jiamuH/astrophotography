"""Galaxies of the IC 1472 field from stack_field.fits -> plots/galaxies_field.png (whole field, marked) and plots/galaxies_closeups.png
Usage: python3 plot_galaxies.py [--test]"""
import sys,numpy as np,matplotlib,warnings; warnings.filterwarnings('ignore'); matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits; from astropy.wcs import WCS; from scipy.ndimage import gaussian_filter,shift
from matplotlib.patches import Ellipse
T='_test' if '--test' in sys.argv else ''; h=fits.open('stack_field%s.fits'%T); im=h[0].data.astype('f4'); wt=h[1].data; w=WCS(h[0].header).celestial; SC=2.07; z=np.load('photometry.npz'); cat=z['cat']; G=cat[:,2]
L=[('NGC~7497',347.26458,18.1775,3.63,.47,45,.0038),('UGC~12350',346.3325,16.86694,1.95,.53,97,.0064),('UGCA~436',347.49958,18.44806,1.17,.03,0,.0054),('IC~1472',347.27792,17.25944,1.02,.25,66,.0165),('UGC~12367',346.75542,17.14583,.95,.71,44,None),('UGC~12440',348.59042,16.45583,.89,.34,148,.0315),('NGC~7468',345.74625,16.60444,.87,.14,31,.0125),('UGC~12342',346.2225,16.67917,.85,.44,119,.0286),('CGCG~453{-}66',346.40458,16.45833,.72,.09,41,.0237)]
# put red and blue onto green: shift that varies linearly over the field, from bright stars
def smooth(q,s): g=np.isfinite(q); a=gaussian_filter(np.where(g,q,0),s); b=gaussian_filter(g.astype('f4'),s); return np.where(b>.05,a/np.maximum(b,.05),0)
X=np.column_stack(w.all_world2pix(cat[:,0],cat[:,1],0)); ny,nx=im.shape[1:]; use=(G>8.8)&(G<11.3)&(X[:,0]>400)&(X[:,0]<nx-400)&(X[:,1]>400)&(X[:,1]<ny-400)
def cen(q,x,y):
    for _ in range(4): i,j=int(round(y)),int(round(x)); c=q[i-5:i+6,j-5:j+6]; c=(c-np.median(q[i-12:i+13,j-12:j+13])).clip(0); Y,X_=np.mgrid[i-5:i+6,j-5:j+6]; x,y=(c*X_).sum()/c.sum(),(c*Y).sum()/c.sum()
    return x,y
def cut(q,x,y,r): i,j=int(round(y)),int(round(x)); return q[max(0,i-r):i+r+1,max(0,j-r):j+r+1]
C=[]
for s in np.where(use)[0]:
    x,y=X[s]; i,j=int(round(y)),int(round(x)); v=[]
    for c in range(3):
        t=im[c,i-25:i+26,j-25:j+26]
        if np.isfinite(t).mean()<.5: break
        v.append(cen(smooth(t,.8),x-j+25,y-i+25))
    if len(v)==3: C.append([x/nx-.5,y/ny-.5]+[v[c][a]-v[1][a] for c in (0,2) for a in (0,1)])
C=np.array(C); A=np.column_stack([np.ones(len(C)),C[:,:2]]); D={}
for k,(c,a) in enumerate(((0,0),(0,1),(2,0),(2,1))):
    g=np.isfinite(C[:,2+k]); 
    for _ in range(6): p=np.linalg.lstsq(A[g],C[g,2+k],rcond=None)[0]; r=C[:,2+k]-A@p; g=abs(r)<3*1.4826*np.nanmedian(abs(r[g]))
    D[c,a]=p
print('colour shifts at the centre [pixels of 2.07 arcsec]: red %.2f %.2f, blue %.2f %.2f, from %d stars'%(D[0,0][0],D[0,1][0],D[2,0][0],D[2,1][0],len(C)))
def stamp(x,y,r,s):
    """Aligned, slightly smoothed red, green, blue cutout centred on x,y."""
    i,j=int(round(y)),int(round(x)); R=r+12; o=np.full((3,2*R+1,2*R+1),np.nan,'f4'); y0,y1,x0,x1=max(0,i-R),min(ny,i+R+1),max(0,j-R),min(nx,j+R+1); o[:,y0-i+R:y1-i+R,x0-j+R:x1-j+R]=im[:,y0:y1,x0:x1]; v=np.array([1,x/nx-.5,y/ny-.5]); out=[]
    for c in range(3): q=smooth(o[c],s); q=q if c==1 else shift(q,(-D[c,1]@v,-D[c,0]@v),order=1); out.append(q[12:-12,12:-12])
    return np.stack(out)
# colour balance: an average star of colour like the Sun is white
F=[]
for s in np.where(use&(abs(cat[:,3]-cat[:,4]-.82)<.12))[0]: t=stamp(*X[s],12,.8); t=t-np.median(t,(1,2))[:,None,None]; F.append(t[:,5:20,5:20].sum((1,2)))
F=np.array(F); bal=np.nanmedian(F[:,1:2]/F,0); print('colour balance',np.round(bal,2),'from',len(F),'stars')
def rgb(t,lo,soft,top):
    e=((t/bal[:,None,None]).max(0)-12000)/18000; e=gaussian_filter(e.clip(0,1),1.5)*1.3; e=e.clip(0,1); t=t*(1-e)+t.max(0)*e      # saturated star cores have no colour left: make them white
    I=t.mean(0); f=np.arcsinh((I-lo).clip(0)/soft)/np.arcsinh((top-lo)/soft); q=(t-lo).clip(0)*(f/np.maximum(I-lo,1e-3)); m=q.max(0); return np.moveaxis(np.where(m>1,q/np.maximum(m,1e-6),q),0,-1).clip(0,1)
plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20}); plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
fig,ax=plt.subplots(3,3,figsize=(15,15)); ell=lambda x,y,d,r,pa,f,**k:Ellipse((x,y),d*60/SC*f*10**-r,d*60/SC*f,angle=pa,fill=False,**k)
for a,(n,ra,de,d,r,pa,zz) in zip(ax.flat,L):
    x,y=map(float,w.all_world2pix(ra,de,0)); R=int(max(1.25*d,2.)*60/SC/1.2); t=stamp(x,y,R,1.1)*bal[:,None,None]; b=np.median(t,(1,2)); t=t-b[:,None,None]; s=1.4826*np.median(abs(t.mean(0)-np.median(t.mean(0)))); a.imshow(rgb(t,-3*s,3.5*s,90*s),origin='lower',interpolation='bicubic'); a.set_xticks([]); a.set_yticks([])
    a.text(.04,.96,r'$\rm %s$'%n,transform=a.transAxes,color='w',va='top',fontsize=24); l=60/SC; q=2*R
    if zz: a.text(.04,.87,r'$z=%.4f$'%zz,transform=a.transAxes,color='w',va='top',fontsize=18)
    a.plot([.95*q-l,.95*q],[.06*q]*2,color='w',lw=3); a.text(.95*q-l/2,.08*q,r'$\rm 1~arcmin$',color='w',ha='center',va='bottom',fontsize=16)
    i,j=R,R; e=3; print('%-16s centre signal %.1f times the pixel noise'%(n,t.mean(0)[i-e:i+e+1,j-e:j+e+1].mean()/s))
plt.subplots_adjust(left=.005,right=.995,top=.995,bottom=.005,wspace=.015,hspace=.015); fig.savefig('plots/galaxies_closeups%s.png'%T,dpi=200); plt.close()
K=2; H=[]
for c in range(3): q=np.nan_to_num(smooth(im[c],.9)); H.append(shift(q,(0,0) if c==1 else (-D[c,1][0],-D[c,0][0]),order=1)[:ny//K*K,:nx//K*K].reshape(ny//K,K,nx//K,K).mean((1,3)))
cov=gaussian_filter(wt[1],6); cov=(cov>.5*np.median(cov[ny//2-300:ny//2+300,nx//2-300:nx//2+300])).astype('f4'); cov=gaussian_filter(cov,3)[:ny//K*K,:nx//K*K][::K,::K]>.9
t=np.stack(H)*bal[:,None,None]; t-=np.median(t[:,cov],1)[:,None,None]; s=1.4826*np.median(abs(t.mean(0)[cov]-np.median(t.mean(0)[cov]))); q=rgb(t,-3.5*s,5*s,150*s)*cov[...,None]; yy,xx=np.where(cov); b=(xx.min(),xx.max(),yy.min(),yy.max()); f=plt.figure(figsize=(16,16*(b[3]-b[2])/(b[1]-b[0]))); a=f.add_axes([0,0,1,1]); a.imshow(q,origin='lower',interpolation='antialiased'); a.axis('off')
for n,ra,de,d,r,pa,zz in L+[('',347.21583,17.31389,.74,.41,66,0)]:
    if not n: continue
    x,y=w.all_world2pix(ra,de,0)/np.array(K) if False else np.array(w.all_world2pix(ra,de,0))/K; m=max(1.6*d*60/SC/K/2*1.3,26); a.add_patch(plt.Circle((x,y),m,fill=False,color='#7fe3ff',lw=1.6)); up=y<b[3]-250; a.text(x,y+(m+10)*(1 if up else -1),r'$\rm %s$'%n,color='#7fe3ff',ha='center',va='bottom' if up else 'top',fontsize=19)
for n,ra,de,cl in (('DY~Pegasi',347.21329,17.21556,'#ffd34d'),('Quasar',347.19028,17.76394,'#ff8fa3')): x,y=np.array(w.all_world2pix(ra,de,0))/K; a.add_patch(plt.Circle((x,y),18,fill=False,color=cl,lw=1.6)); a.text(x,y-28,r'$\rm %s$'%n,color=cl,ha='center',va='top',fontsize=19)
a.set_xlim(b[0],b[1]); a.set_ylim(b[2],b[3]); f.savefig('plots/galaxies_field%s.png'%T,dpi=200); print('saved plots/galaxies_closeups%s.png and plots/galaxies_field%s.png'%(T,T))
