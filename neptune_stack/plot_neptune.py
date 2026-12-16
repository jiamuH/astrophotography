"""Check the Triton excess against bright stars, then draw the wide view and the close-up."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits; from astropy.wcs import WCS; from scipy.ndimage import shift
im,h=fits.getdata('neptune_stack.fits',header=True); w=WCS(h,naxis=2); L=im.mean(0)
N=np.array([3120.43,2087.87]); D=np.array([4.954,6.245])
def excess(x,y):
    Y,X=np.mgrid[int(y)-20:int(y)+21,int(x)-20:int(x)+21]; S=L[Y,X]; sep=np.hypot(*D); a0=np.arctan2(D[1],D[0])
    v=[S[np.hypot(X-x-sep*np.cos(a0+t),Y-y-sep*np.sin(a0+t))<3].sum() for t in np.radians(np.arange(0,360,15))]; return (v[0]-np.median(v[3:-2]))/S[np.hypot(X-x,Y-y)<6].sum()
def cen(x,y,r=6):
    for _ in range(10):
        Y,X=np.mgrid[int(y)-r:int(y)+r+1,int(x)-r:int(x)+r+1]; q=(L[Y,X]*np.exp(-((X-x)**2+(Y-y)**2)/8)).clip(0); x,y=(q*X).sum()/q.sum(),(q*Y).sum()/q.sum()
    return x,y
print('Neptune: excess/total flux %.5f (Triton expected %.5f)'%(excess(*N),10**(-.4*(13.498-7.738))))
for r,d,m in np.genfromtxt('gaia_bright.tsv',delimiter='\t',usecols=(0,1,2)):
    p=[float(v) for v in w.all_world2pix(r,d,0)]
    if not(40<p[0]<L.shape[1]-40 and 40<p[1]<L.shape[0]-40): continue
    c=cen(p[0]+5.3,p[1]); print('star G %.2f at %.0f px from Neptune, peak %.0f: excess/total %.5f'%(m,np.hypot(*(np.array(c)-N)),L[int(c[1]+.5),int(c[0]+.5)],excess(*c)))
plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20})
plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
# white balance from the stars' median colour
st=L>60; wb=[np.median(im[1][st]/im[c][st].clip(1)) for c in range(3)]; print('white balance',wb)
def view(hw,hh,soft,top,name,lab,bar,bartext,fs):
    x0,y0=int(N[0]),int(N[1]); c=np.stack([im[k,y0-hh:y0+hh,x0-hw:x0+hw]*wb[k] for k in range(3)],-1)
    I=c.mean(-1,keepdims=True).clip(0); s=np.arcsinh(I/soft)/np.arcsinh(top/soft); rgb=np.clip(c/np.maximum(I,4)*s+.06,0,1)
    f=plt.figure(figsize=fs); a=f.add_axes([0,0,1,1]); a.imshow(rgb,extent=(x0-hw-.5,x0+hw-.5,y0+hh-.5,y0-hh-.5),interpolation='bicubic' if hw<100 else 'antialiased'); a.axis('off')
    for n,p,dx,dy,r in lab:
        l=np.hypot(dx,dy); a.plot([p[0]+dx/l*r,p[0]+dx],[p[1]+dy/l*r,p[1]+dy],color='w',lw=2); a.text(p[0]+dx*1.08,p[1]+dy*1.08,r'$\rm %s$'%n,color='w',ha='left' if dx>0 else 'right',va='center',fontsize=26)
    X=x0+hw*.92; Yb=y0+hh*.9; a.plot([X-bar,X],[Yb]*2,color='w',lw=3); a.text(X-bar/2,Yb-hh*.03,r'$\rm %s$'%bartext,color='w',ha='center',va='bottom')
    f.savefig('plots/'+name,dpi=200); plt.close(f)
px=3600*np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix))); print('pixel scale',px)
view(1500,1000,12,2500,'neptune_field.png',[('Neptune',N,170,-110,28)],30*60/px,'30~arcmin',(15,10))
view(45,30,15,2500,'neptune_triton.png',[('Neptune',N,-14,-9,5),('Triton',N+D,13,6,3.2)],20/px,'20~arcsec',(12,8))
