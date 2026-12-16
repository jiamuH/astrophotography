"""Find Neptune and test for Triton at the JPL Horizons position; pixel positions from frame 1's WCS, refined on nearby Gaia stars."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np; from astropy.io import fits; from astropy.wcs import WCS
im,h=fits.getdata('neptune_stack.fits',header=True); w=WCS(h,naxis=2); L=im.mean(0)
g=np.genfromtxt('gaia.tsv',delimiter='\t',usecols=(0,1,2))
def cen(x,y,r=5,n=8):
    for _ in range(n):
        Y,X=np.mgrid[int(y)-r:int(y)+r+1,int(x)-r:int(x)+r+1]; q=L[Y,X]*np.exp(-((X-x)**2+(Y-y)**2)/(2*2.**2)); q=q.clip(0); x,y=(q*X).sum()/q.sum(),(q*Y).sum()/q.sum()
    return x,y
def pix(r,d): return np.array([float(v) for v in w.all_world2pix(r,d,0)])
b=[]
for r,d,m in g[g[:,2]<13.5]:
    p=pix(r,d); c=cen(*p); b.append([*p,*(np.array(c)-p),m])
b=np.array(b); print('Gaia stars nearby: offset x,y,mag\n',np.round(b[:,2:],2)); off=np.median(b[:,2:4],0)
N=pix(1.684495,-0.78630)+off; T=pix(1.68254,-0.79045)+off; Nm=np.array(cen(*N)); print('Neptune predicted',N,'measured',Nm,'peak',L[int(N[1]+.5),int(N[0]+.5)])
Tp=Nm+T-N; d=T-N; print('Triton predicted',Tp,'separation px',np.hypot(*d))
Y,X=np.mgrid[:L.shape[0],:L.shape[1]][:, int(Nm[1])-60:int(Nm[1])+61,int(Nm[0])-60:int(Nm[0])+61]; S=L[Y,X]
R=np.hypot(X-Nm[0],Y-Nm[1]); ap=lambda x,y,r=3:(np.hypot(X-x,Y-y)<r)
sep=np.hypot(*d); a0=np.arctan2(d[1],d[0]); ring=[]
for a in np.arange(0,360,15):
    v=S[ap(Nm[0]+sep*np.cos(a0+np.radians(a)),Nm[1]+sep*np.sin(a0+np.radians(a)))].sum(); ring.append(v); print('angle from Triton %3d deg: flux %.0f'%(a,v))
ring=np.array(ring); o=ring[3:-2]; print('Triton excess %.0f, scatter of other angles %.0f -> %.1f sigma'%(ring[0]-np.median(o),o.std(),(ring[0]-np.median(o))/o.std()))
m=b[:,4]; fl=np.array([L[np.hypot(*np.ogrid[-12:13,-12:13])<0].sum() if 0 else (L[int(y+v)-12:int(y+v)+13,int(x+u)-12:int(x+u)+13]*(np.hypot(*(np.mgrid[-12:13,-12:13]))<3.2)).sum() for x,y,u,v,_ in b])
zp=np.median(m+2.5*np.log10(fl)); print('zero point',zp,'scatter',np.std(m+2.5*np.log10(fl)),'Triton mag',zp-2.5*np.log10(ring[0]-np.median(o)))
i=np.hypot((g[:,0]-1.68254),(g[:,1]+0.79045))*3600; j=np.argsort(i)[:3]; print('nearest Gaia stars to Triton: distance arcsec, G',i[j],g[j,2])
