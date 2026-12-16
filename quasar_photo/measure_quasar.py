"""Aperture photometry at the quasar position, calibrated on nearby Gaia stars."""
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image
w=WCS(fits.getheader('IMG_3955.wcs'),naxis=2)
im=np.array(Image.open('/Users/jiamuh/Downloads/IMG_3955.JPG').convert('RGB')).astype(float).mean(2)
rows=[l.split('\t') for l in open('gaia.tsv') if l[:1].isdigit()]
ra,de,G=np.array([[float(v) if v.strip() else np.nan for v in r[:3]] for r in rows]).T
x,y=w.all_world2pix(ra,de,0); qx,qy=map(float,w.all_world2pix(55.46321304,17.34716435,0))
def cen(x0,y0,h=4):
    i,j=round(y0),round(x0); c=im[i-h:i+h+1,j-h:j+h+1]; b=np.median(im[i-12:i+13,j-12:j+13]); c=np.clip(c-b-8,0,None)
    Y,X=np.mgrid[i-h:i+h+1,j-h:j+h+1]; return (c*X).sum()/c.sum()-x0,(c*Y).sum()/c.sum()-y0
s=(G>10)&(G<13.5); d=np.array([cen(a,b) for a,b in zip(x[s],y[s])]); dx,dy=np.median(d,0)
print('local shift',dx,dy,'scatter',d.std(0),s.sum()); x+=dx;y+=dy;qx+=dx;qy+=dy
Y,X=np.indices(im.shape)
def phot(a,b,r=2.5):
    i,j=int(round(b)),int(round(a)); S=np.s_[i-15:i+16,j-15:j+16]; R=np.hypot(X[S]-a,Y[S]-b); c=im[S]
    return (c[R<=r]-np.median(c[(R>7)&(R<14)])).sum()
rng=np.random.default_rng(1); bl=[]
while len(bl)<1500:
    a,b=qx+rng.uniform(-200,200),qy+rng.uniform(-200,200)
    if np.hypot(x-a,y-b).min()>8: bl.append(phot(a,b))
bl=np.array(bl); m0=np.median(bl); sg=1.4826*np.median(abs(bl-m0))
print('blank',m0,sg)
F=np.array([phot(a,b) for a,b in zip(x,y)]); sn=(F-m0)/sg
iso=np.array([np.sort(np.hypot(x-a,y-b))[1]>8 for a,b in zip(x,y)])
for lo in np.arange(11,18.5,.5):
    k=iso&(G>=lo)&(G<lo+.5)
    if k.any(): print('G %.1f-%.1f n %d median S/N %.1f  frac>3sig %.2f'%(lo,lo+.5,k.sum(),np.median(sn[k]),(sn[k]>3).mean()))
f=phot(qx,qy); print('QSO px',qx,qy,'S/N',(f-m0)/sg,'blank frac above',(bl>=f).mean())
for k in np.argsort(np.hypot(x-qx,y-qy))[:8]: print('near G',G[k],'dist',np.hypot(x[k]-qx,y[k]-qy),'S/N',sn[k])
i,j=round(qy),round(qx); print(im[i-5:i+6,j-5:j+6].round().astype(int))
Image.open('/Users/jiamuh/Downloads/IMG_3955.JPG').crop((j-60,i-60,j+60,i+60)).resize((960,960),0).save('plots/quasar_zoom_unannotated.png')
