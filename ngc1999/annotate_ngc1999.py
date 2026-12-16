"""Label plots/ngc1999_full.png -> plots/ngc1999_annotated.png. Positions come from SIMBAD by name."""
import subprocess,re,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from urllib.parse import quote; from astropy.io import fits; from astropy.wcs import WCS; from astropy.coordinates import SkyCoord; import astropy.units as u
plt.rcParams.update({'text.usetex':True,'font.family':'serif','font.weight':'heavy','font.size':20}); plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
im=plt.imread('plots/ngc1999_full.png'); ny,nx=im.shape[:2]; w=WCS(fits.getheader('ngc1999_stack.fits'),naxis=2); m=100   # 40 processing margin + 60 trimmed border
import json,os; C=json.load(open('simbad_positions.json')) if os.path.exists('simbad_positions.json') else {}
def where(n):
    if n in C: return SkyCoord(*C[n],unit='deg')
    o=subprocess.run(['curl','-s','-m','12','https://simbad.cfa.harvard.edu/simbad/sim-id?Ident=%s&output.format=ASCII'%quote(n)],capture_output=True,text=True).stdout
    s=re.search(r'Coordinates\(ICRS,ep=J2000,eq=2000\): (\S+ \S+ \S+)\s+(\S+ \S+ \S+)',o); c=SkyCoord(s[1],s[2],unit=('hourangle','deg')) if s else None
    if s: C[n]=[c.ra.deg,c.dec.deg]; json.dump(C,open('simbad_positions.json','w'))
    return c
px=lambda c:np.array([float(v) for v in w.world_to_pixel(c)])-m
N,G,S,V='#7fe3ff','#ffb36b','#ffffff','#ffe14d'   # nebulae, galaxies, bright stars, variable stars
T=[('NGC 1999',r'NGC~1999',N,60,(190,-160)),('HH 1',r'HH~1',N,34,(190,-60)),('HH 2',r'HH~2',N,34,(190,80)),('IC 430',r'IC~430',N,60,(190,90)),('IC 421',r'IC~421~(galaxy)',G,75,(-190,130)),('MCG-01-15-002',r'MCG\mbox{-}01\mbox{-}15\mbox{-}002~(galaxy)',G,50,(-190,-110)),
('[B77] 120',r'[B77]~120',N,80,(200,90)),('Reipurth 39',r'Reipurth~39',N,60,(-190,-90)),('GN 05.39.5',r'GN~05.39.5',N,70,(190,-90)),('HH 1122',r'HH~1122',N,50,(190,-90)),
('iot Ori',r'$\iota$~Orionis',S,60,(-200,60)),('HD 36960',r'HD~36960',S,60,(200,60)),('ups Ori',r'$\upsilon$~Orionis',S,55,(-200,30)),('49 Ori',r'49~Orionis',S,55,(-190,100)),('HD 37481',r'HD~37481',S,50,(-190,-90)),('HD 37209',r'HD~37209',S,50,(-190,90)),
('V1162 Ori',r'V1162~Orionis',V,36,(190,-90)),('BF Ori',r'BF~Orionis',V,36,(-190,-70)),('TYC 5333-24-1',r'TYC~5333\mbox{-}24\mbox{-}1',V,36,(190,90)),('ASAS J053121-0723.7',r'ASAS~J053121{-}0723.7',V,36,(-190,110))]
f=plt.figure(figsize=(nx/300,ny/300)); a=f.add_axes([0,0,1,1]); a.imshow(im,interpolation='antialiased'); a.axis('off')
for q,n,c,r,(dx,dy) in T:
    s=where(q) if q!='ASAS J053121-0723.7' else SkyCoord('05 31 21 -07 23 42',unit=('hourangle','deg'))
    if s is None: print('NOT FOUND',q); continue
    x,y=px(s); x+=5; L=np.hypot(dx,dy); print('%-22s %s  x %.0f y %.0f'%(q,s.to_string('hmsdms',precision=0),x,y))
    if not(0<x<nx and 0<y<ny): print('   outside the image'); continue
    a.add_patch(plt.Circle((x,y),r,fill=False,color=c,lw=1.3)); a.plot([x+dx/L*r,x+dx],[y+dy/L*r,y+dy],color=c,lw=1.1)
    a.text(x+dx+np.sign(dx)*18,y+dy,r'$\rm %s$'%n.replace('$',''),color=c,ha='left' if dx>0 else 'right',va='center',fontsize=15)
a.text(3960,190,r'$\rm Orion~Nebula~(lower~part)$',color=N,fontsize=15,va='center')
o=np.array([330.,ny-330.]); s=w.pixel_to_world(*(o+m))
for k,ang in (('N',0),('E',90)):
    d=px(s.directional_offset_by(ang*u.deg,10*u.arcmin))-o; d/=np.hypot(*d); a.annotate('',o+200*d,o,arrowprops=dict(arrowstyle='-|>',color='w',lw=2)); a.text(*(o+250*d),r'$\rm %s$'%k,color='w',ha='center',va='center',fontsize=16)
sc=3600*np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix))); b=1800/sc; a.plot([nx-170-b,nx-170],[ny-120]*2,color='w',lw=2.5); a.text(nx-170-b/2,ny-150,r'$\rm 30~arcmin$',color='w',ha='center',va='bottom',fontsize=16)
a.set_xlim(0,nx); a.set_ylim(ny,0); f.savefig('plots/ngc1999_annotated.png',dpi=200)
