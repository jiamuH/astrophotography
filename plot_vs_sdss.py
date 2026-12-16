"""Galaxies after RC-Astro beside the same patch from SDSS (hips2fits SDSS9 colour), north up, east left -> <name>/plots/<name>_galaxies_vs_sdss.png
Usage: python3 plot_vs_sdss.py --name m96   (needs <name>/<name>_stack.fits solved with python3 -m pipeline.astrometry, <name>/rcastro/ from the finishing step,
and <name>/sdss_panels.csv with label (LaTeX), ra, dec, width_arcmin). Panels are pairs in 3 rows of 6; SDSS cutouts are cached in <name>/surveys/.
Brightness: arcsinh of the denoised image plus 15 % of the sharpened one (same as the IC 2423 comparison); colour from the same images smoothed over
--colour-smooth original pixels (default 2.5), because toward the corners red and blue are less sharp than green; white level 600 counts, or 1.1 times
the panel's brightest point after smoothing over 3 panel pixels (galaxy cores stay, compact stars are spread) where that is brighter, so bright cores are not clipped into flat discs; scale bar 1 arcmin (30 arcsec for panels under 3 arcmin)."""
import os,csv,argparse,urllib.parse,urllib.request,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits; from scipy.ndimage import map_coordinates,gaussian_filter,maximum_filter
from pipeline.astrometry import load
ap=argparse.ArgumentParser(); ap.add_argument('--name',required=True); ap.add_argument('--colour-smooth',type=float,default=2.5,help='smoothing [original pixels] of the images the colour is taken from'); o=ap.parse_args(); D=o.name+'/'
plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20}); plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
topix,_=load(D+o.name+'_stack.fits'); L=[(r['label'],float(r['ra']),float(r['dec']),float(r['width_arcmin'])) for r in csv.DictReader(open(D+'sdss_panels.csv'))]
rd=lambda q:fits.open(D+'rcastro/%s.fits'%q,memmap=True)[0].data; den,sha=rd('2_denoised'),rd('1_sharp'); rows=(len(L)+2)//3; fig,ax=plt.subplots(rows,6,figsize=(30,5*rows)); os.makedirs(D+'surveys',exist_ok=True); os.makedirs(D+'plots',exist_ok=True)
for k,(nm,ra,de,w) in enumerate(L):
    a,b=ax.flat[2*k],ax.flat[2*k+1]; N=180; s=(np.arange(N)+.5-N/2)*w/60/N; gx,gy=np.meshgrid(-s,-s); X,Y=topix((ra+gx/np.cos(np.radians(de))).ravel(),(de+gy).ravel())
    y0,y1,x0,x1=max(int(Y.min())-5,0),int(Y.max())+6,max(int(X.min())-5,0),int(X.max())+6
    c=(.85*den[:,y0:y1,x0:x1]+.15*sha[:,y0:y1,x0:x1]).astype('f4')*100000; c-=np.median(c,(1,2))[:,None,None]; q=np.stack([map_coordinates(v,[Y-y0,X-x0],order=3,cval=0).reshape(N,N) for v in c]); cs=np.stack([map_coordinates(gaussian_filter(v,o.colour_smooth),[Y-y0,X-x0],order=1,cval=0).reshape(N,N) for v in c])
    I=q.mean(0); top=max(600.,1.1*gaussian_filter(I,3).max()); g=np.arcsinh((I+4).clip(0)/5)/np.arcsinh(top/5.); print('%-24s white level %.0f counts'%(nm.replace('~',' '),top)); C=cs; M=C.mean(0); r=np.moveaxis(g*((C+6)/(M+6).clip(3)).clip(.4,1.9),0,-1); r/=np.maximum(r.max(2,keepdims=True),1)
    a.imshow(r.clip(0,1)); fn=D+'surveys/sdss_%.4f_%.4f_%.1f.jpg'%(ra,de,w)
    if not os.path.exists(fn): urllib.request.urlretrieve('https://alasky.cds.unistra.fr/hips-image-services/hips2fits?'+urllib.parse.urlencode(dict(hips='CDS/P/SDSS9/color',ra=ra,dec=de,fov=w/60,width=900,height=900,projection='TAN',format='jpg')),fn)
    b.imshow(plt.imread(fn),extent=(-.5,N-.5,N-.5,-.5)); a.text(.04,.96,r'$\rm %s$'%nm,transform=a.transAxes,color='w',va='top',fontsize=22)
    for v,m in ((a,r'FC{-}60CB~(60~mm)'),(b,r'SDSS~(2.5~m)')):
        v.set_xticks([]); v.set_yticks([]); v.text(.04,.04,r'$\rm %s$'%m,transform=v.transAxes,color='#ffd34d',va='bottom',fontsize=20); l=N/w*(1 if w>3 else .5); v.plot([.95*N-l,.95*N],[.94*N]*2,color='w',lw=3); v.set_xlim(-.5,N-.5); v.set_ylim(N-.5,-.5)
    a.text(.95*N-l/2,.92*N,r'$\rm 1~arcmin$' if w>3 else r'$\rm 30~arcsec$',color='w',ha='center',va='bottom',fontsize=16)
for v in ax.flat[2*len(L):]: v.axis('off')
plt.subplots_adjust(left=.005,right=.995,top=.995,bottom=.005,wspace=.015,hspace=.015); fn=D+'plots/%s_galaxies_vs_sdss.png'%o.name; fig.savefig(fn,dpi=200); print('saved',fn)
