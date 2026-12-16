"""Mark tonight's targets on the plate-solved preview. Usage: python3 annotate_preview.py image.jpg solved.wcs output.png"""
import sys,warnings; warnings.filterwarnings('ignore')
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits; from astropy.wcs import WCS; from astropy.coordinates import SkyCoord; import astropy.units as u
plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20})
plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
im=plt.imread(sys.argv[1]); ny,nx=im.shape[:2]; w=WCS(fits.getheader(sys.argv[2]))
px=lambda s:np.array([float(v) for v in w.world_to_pixel(s)])
# name, position, circle radius [pixels], label offset [pixels]
T=[(r'$\rm DY~Pegasi$','23 08 51.2 +17 12 56','#ffd34d',(170,130)),
   (r'$\rm IC~1472~(galaxy)$','23 09 07 +17 15 33','#7fe3ff',(-170,-130)),
   (r'$\rm Quasar~J2308{+}1745~({\it z}=1.15)$','23 08 45.67 +17 45 50.2','#ff8fa3',(170,-110))]
f=plt.figure(figsize=(15.62,10.44)); a=f.add_axes([0,0,1,1]); a.imshow(np.clip(im/255.*1.25,0,1),interpolation='antialiased'); a.axis('off')
for n,p,c,(dx,dy) in T:
    x,y=px(SkyCoord(p,unit=('hourangle','deg'))); r=24; L=np.hypot(dx,dy)
    a.add_patch(plt.Circle((x,y),r,fill=False,color=c,lw=1.8))
    a.plot([x+dx/L*r,x+dx],[y+dy/L*r,y+dy],color=c,lw=1.5)
    a.text(x+dx+np.sign(dx)*12,y+dy,n,color=c,ha='left' if dx>0 else 'right',va='center',fontsize=22)
# compass and scale bar
o=np.array([260.,ny-300.]); s=w.pixel_to_world(*o)
for k,ang in (('N',0),('E',90)):
    d=px(s.directional_offset_by(ang*u.deg,10*u.arcmin))-o; d/=np.hypot(*d)
    a.annotate('',o+150*d,o,arrowprops=dict(arrowstyle='-|>',color='w',lw=2)); a.text(*(o+185*d),r'$\rm %s$'%k,color='w',ha='center',va='center')
b=30*60/4.138; a.plot([nx-120-b,nx-120],[ny-100]*2,color='w',lw=3); a.text(nx-120-b/2,ny-125,r'$\rm 30~arcmin$',color='w',ha='center',va='bottom')
a.set_xlim(0,nx); a.set_ylim(ny,0); f.savefig(sys.argv[3],dpi=200)
