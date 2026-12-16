"""Annotate the photo with the quasar position, bright stars and a compass."""
import argparse, warnings; warnings.filterwarnings('ignore')
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.table import Table
from PIL import Image
plt.rcParams.update({'text.usetex': True, 'axes.linewidth': 2, 'font.family': 'serif', 'font.weight': 'heavy', 'font.size': 20})
plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath} \usepackage{bm} \boldmath'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--roman',action='store_true',help='overlay the Roman Wide Field Instrument footprint')
parser.add_argument('--position-angle',type=float,default=167.0,help='direction of the instrument +Y axis, degrees east of north')
args=parser.parse_args()
w=WCS(fits.getheader('IMG_3955.wcs'),naxis=2)
im=np.array(Image.open('/Users/jiamuh/Downloads/IMG_3955.JPG').convert('RGB')); H,W=im.shape[:2]
SCALE=4.131; QX,QY=1559.15,1049.05   # quasar pixel, including the local Gaia shift
def compass(ax,x,y,L):
    c=SkyCoord(*w.all_pix2world(QX,QY,0),unit='deg')
    for pa,n in ((0,'N'),(90,'E')):
        p=c.directional_offset_by(pa*u.deg,0.2*u.deg); a,b=w.all_world2pix(p.ra.deg,p.dec.deg,0)
        v=np.array([a-QX,b-QY]); v/=np.hypot(*v)
        ax.annotate('',(x+L*v[0],y+L*v[1]),(x,y),arrowprops=dict(arrowstyle='->',color='w',lw=2))
        ax.text(x+1.25*L*v[0],y+1.25*L*v[1],r'$\rm %s$'%n,color='w',ha='center',va='center')
def ticks(ax,x,y,r1,r2):
    ax.plot([x+r1,x+r2],[y,y],color='red',lw=2); ax.plot([x,x],[y-r1,y-r2],color='red',lw=2)
def new():
    fig=plt.figure(figsize=(W/200,H/200)); ax=fig.add_axes([0,0,1,1]); ax.axis('off'); return fig,ax
fig,ax=new(); ax.imshow(im,interpolation='none'); ticks(ax,QX,QY,14,60)
ax.text(QX+75,QY,r'$\rm J0341{+}1720~({\it z}=3.69,~{\it G}=16.7)$',color='red',va='center')
def mark(n,x,y,col,side='right',ls='-',r=26,dy=0):
    ax.add_patch(plt.Circle((x,y),r,fill=False,ec=col,lw=1.5,ls=ls)); d=1 if side=='right' else -1
    ax.text(x+d*(r+10),y+dy,r'$\rm %s$'%n.replace(' ','~').replace('-','{-}').replace('+','{+}'),color=col,va='center',ha='left' if d>0 else 'right',fontsize=14)
STARS=[('HD 22694',54.88998984385,18.38491515386),('HD 22309',54.01315736,16.46747002),('HD 23501',56.58562104,16.37413405),('TYC 1239-50-1',55.45791487,17.33491457)]
skip=('HD  22570A','TYC 1235-831-1')   # duplicate entries of stars already in the list
STARS+=[(' '.join(str(t['main_id']).split()),t['ra'],t['dec']) for t in Table.read('stars.csv',format='ascii.csv') if t['V']<9.3 and t['main_id'] not in skip]
for n,ra,de in STARS:
    x,y=map(float,w.all_world2pix(ra,de,0))
    if 10<x<W-10 and 10<y<H-10: mark(n,x,y,'cyan','left' if n in ('TYC 1239-50-1','HD 23142','HD 22330') else 'right',r=12 if n.startswith('TYC') else 26,dy=14 if n=='HD 23501' else 0)
# galaxies: solid circle = visible in the photo, dashed circle = catalogue position only
GAL={'IC 1977':('IC 1977','-'),'2MASX J03450802+1837323':('2MASX J0345+1837','-'),'Z 465-6':('CGCG 465-6','--'),
     '2MASX J03375371+1651273':('2MASX J0337+1651','--'),'2MASX J03490378+1703008':('2MASX J0349+1703','--')}
for t in Table.read('galaxies.csv',format='ascii.csv'):
    k=' '.join(str(t['main_id']).split())
    if k in GAL:
        x,y=map(float,w.all_world2pix(t['ra'],t['dec'],0)); mark(GAL[k][0],x,y,'lime','left' if x>W-420 else 'right',GAL[k][1],dy=34 if 'J0349' in GAL[k][0] else 0)
compass(ax,230,1370,170)
L=1800/SCALE; ax.plot([120,120+L],[2030,2030],color='w',lw=3); ax.text(120+L/2,2012,r"$\rm 30~arcmin$",color='w',ha='center',va='bottom')
if args.roman:
    from roman_footprint import detector_corners
    from matplotlib.path import Path
    quasar=SkyCoord(55.46321304,17.34716435,unit='deg'); P=[]
    for n,c in detector_corners(quasar,args.position_angle).items():
        xy=np.column_stack(w.all_world2pix(c.ra.deg,c.dec.deg,0)); P.append(xy)
        ax.add_patch(plt.Polygon(xy,fill=False,ec='yellow',lw=2))
        if Path(xy).contains_point((QX,QY)): print('quasar falls on',n)
    P=np.array(P); lo,hi=P.min((0,1)),P.max((0,1)); print('footprint size [arcmin]',(hi-lo)*SCALE/60)
    e=np.roll(P,-1,1); print('detector area [deg^2]',(abs((P[...,0]*e[...,1]-e[...,0]*P[...,1]).sum(1))/2).sum()*(SCALE/3600)**2)
    ax.text((lo[0]+hi[0])/2,hi[1]+14,r'$\rm Roman~WFI$',color='yellow',ha='center',va='top')
ax.set_xlim(-.5,W-.5); ax.set_ylim(H-.5,-.5); fig.savefig('plots/IMG_3955_annotated%s.png'%('_roman' if args.roman else ''),dpi=200); plt.close()
if args.roman: raise SystemExit
fig,ax=new(); ax.imshow(im,interpolation='none'); ticks(ax,QX,QY,4,12)
ax.text(QX+13.5,QY,r'$\rm J0341{+}1720$',color='red',va='center')
ax.text(QX-14.5,QY-17,r'$\rm TYC~1239{-}50{-}1~({\it G}=10.4)$',color='cyan',ha='center')
hw=75; hh=hw*H/W; compass(ax,QX+58,QY+20,12)
L=60/SCALE; ax.plot([QX-68,QX-68+L],[QY+45,QY+45],color='w',lw=3); ax.text(QX-68+L/2,QY+43.5,r'$\rm 1~arcmin$',color='w',ha='center',va='bottom')
ax.set_xlim(QX-hw,QX+hw); ax.set_ylim(QY+hh,QY-hh); fig.savefig('plots/IMG_3955_quasar_zoom.png',dpi=200)
