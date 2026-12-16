"""plots/ic2423_rcastro_galaxies.png: the finished picture with detected SDSS galaxies, named galaxies, OJ 287 and IL Cancri marked.
plots/ic2423_galaxies_vs_sdss.png: nine galaxies after RC-Astro beside the same patch from SDSS, north up. Run finish_ic2423.py and galaxies_ic2423.py first."""
import os,numpy as np,matplotlib,urllib.parse,urllib.request; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits; from astropy.table import Table; from PIL import Image; from scipy.ndimage import map_coordinates,gaussian_filter; from galaxies_ic2423 import topix
Image.MAX_IMAGE_PIXELS=None; plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20}); plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
t=Table.read('galaxies_detected.csv'); pgc=[l.rstrip('\n').split('\t') for l in open('pgc.tsv') if l[:8].strip().isdigit()]; pra,pde=np.array([[float(p[1]),float(p[2])] for p in pgc]).T
def zof(ra,de,r=6.):
    d=np.hypot((t['ra']-ra)*.94,t['dec']-de)*3600; i=d.argmin(); v=t['z'][i]; return float(v) if d[i]<r and not np.ma.is_masked(v) and 0<float(v)<.5 else None
def pname(ra,de): i=np.hypot((pra-ra)*.94,pde-de).argmin(); return pgc[i]
L=[('NGC~2672~\\&~2673',132.3455,19.0748,3.5),('IC~2423',133.69625,20.220556,2.4),('IC~2410~\\&~2411',132.1198,19.0313,3.5),('UGC~4631',132.8163,19.3421,2.6),('NGC~2677',132.5055,19.0098,2.4)]
for ra,de in ((133.6696,20.5836),(134.4696,20.1225),(132.6442,19.3693)): p=pname(ra,de); d=np.hypot((float(p[1])-ra)*.94,float(p[2])-de)*3600; print(ra,de,'nearest HyperLEDA entry %.0f arcsec: PGC %s %s'%(d,p[0].strip(),' '.join(p[-1].split()))); L.append(('PGC~%s'%p[0].strip(),ra,de,2.4))
far=t[(np.array(t['sn'])>25)&(t['petroR90_r']>9)]; far=far[[not np.ma.is_masked(v) and v>.03 for v in far['z']]]; far=[v for v in far if min(np.hypot((v['ra']-a)*.94,v['dec']-b) for _,a,b,_ in L)>.02]; v=far[0]; p=pname(v['ra'],v['dec']); print('ninth: ra %.4f dec %.4f PGC %s %s'%(v['ra'],v['dec'],p[0].strip(),' '.join(p[-1].split())),np.hypot((float(p[1])-v['ra'])*.94,float(p[2])-v['dec'])*3600); L.append(('PGC~%s'%p[0].strip() if np.hypot((float(p[1])-v['ra'])*.94,float(p[2])-v['dec'])*3600<8 else 'SDSS~galaxy',float(v['ra']),float(v['dec']),2.4))
# ---------- marked picture
im=np.asarray(Image.open('plots/ic2423_rcastro.png')); H,W=im.shape[:2]; f=plt.figure(figsize=(16,16*H/W)); a=f.add_axes([0,0,1,1]); a.imshow(im,interpolation='antialiased'); a.axis('off'); n=0
for v in t:
    if v['sn']>5 and min(np.hypot((v['ra']-b)*.94,v['dec']-c) for _,b,c,_ in L)>.01: a.add_patch(plt.Circle((v['x']-12,v['y']-12),26,fill=False,color='#7fe3ff',lw=.8,alpha=.75)); n+=1
for nm,ra,de,c in [(m,b,d,'#7fe3ff') for m,b,d,_ in L]+[('OJ~287',133.703646,20.108511,'#ff8fa3'),('IL~Cancri',133.96426,20.06072,'#ffd34d')]:
    x,y=topix(ra,de)[:,0]-12; r=75 if '&' in nm else 48; up=not nm in('OJ~287','NGC~2677','IC~2410~\\&~2411','IC~2423','UGC~4631'); ha='center' if x<W-350 else 'right'; up=up or nm=='IC~2423'; a.add_patch(plt.Circle((x,y),r,fill=False,color=c,lw=1.8)); a.text(min(x,W-30) if ha=='center' else W-30,y+(-(r+14) if up else r+14),r'$\rm %s$'%nm,color=c,ha=ha,va='bottom' if up else 'top',fontsize=18)
a.set_xlim(0,W); a.set_ylim(H,0); f.savefig('plots/ic2423_rcastro_galaxies.png',dpi=200); plt.close(); print(n,'further galaxies marked')
# ---------- close-ups beside SDSS
rd=lambda q:fits.open('rcastro/%s.fits'%q,memmap=True)[0].data; den,sha=rd('2_denoised'),rd('1_sharp'); fig,ax=plt.subplots(3,6,figsize=(30,15)); os.makedirs('surveys',exist_ok=True)
for k,(nm,ra,de,w) in enumerate(L):
    a,b=ax.flat[2*k],ax.flat[2*k+1]; N=180; s=(np.arange(N)+.5-N/2)*w/60/N; gx,gy=np.meshgrid(-s,-s); X,Y=topix((ra+gx/np.cos(np.radians(de))).ravel(),(de+gy).ravel()); y0,y1,x0,x1=int(Y.min())-5,int(Y.max())+6,int(X.min())-5,int(X.max())+6; y0=max(y0,0); x0=max(x0,0)
    c=(.85*den[:,y0:y1,x0:x1]+.15*sha[:,y0:y1,x0:x1]).astype('f4')*100000; c-=np.median(c,(1,2))[:,None,None]; q=np.stack([map_coordinates(v,[Y-y0,X-x0],order=3,cval=0).reshape(N,N) for v in c]); I=q.mean(0); g=np.arcsinh((I+4).clip(0)/5)/np.arcsinh(600/5.); C=np.stack([gaussian_filter(v,1.2) for v in q]); M=C.mean(0); r=np.moveaxis(g*((C+6)/(M+6).clip(3)).clip(.4,1.9),0,-1); r/=np.maximum(r.max(2,keepdims=True),1); a.imshow(r.clip(0,1),interpolation='bicubic')
    fn='surveys/sdss_%.4f_%.4f.jpg'%(ra,de)
    if not os.path.exists(fn): urllib.request.urlretrieve('https://alasky.cds.unistra.fr/hips-image-services/hips2fits?'+urllib.parse.urlencode(dict(hips='CDS/P/SDSS9/color',ra=ra,dec=de,fov=w/60,width=900,height=900,projection='TAN',format='jpg')),fn)
    b.imshow(plt.imread(fn),extent=(-.5,N-.5,N-.5,-.5)); z=zof(ra,de) if '&' not in nm else None
    a.text(.04,.96,r'$\rm %s$'%nm,transform=a.transAxes,color='w',va='top',fontsize=24)
    if z: a.text(.04,.87,r'$z=%.4f$'%z,transform=a.transAxes,color='w',va='top',fontsize=18)
    for v,m in ((a,r'FC{-}60CB~(60~mm)'),(b,r'SDSS~(2.5~m)')): v.set_xticks([]); v.set_yticks([]); v.text(.04,.04,r'$\rm %s$'%m,transform=v.transAxes,color='#ffd34d',va='bottom',fontsize=20); l=N/w*(1 if w>3 else .5); v.plot([.95*N-l,.95*N],[.94*N]*2,color='w',lw=3); v.set_xlim(-.5,N-.5); v.set_ylim(N-.5,-.5)
    a.text(.95*N-l/2,.92*N,r'$\rm 1~arcmin$' if w>3 else r'$\rm 30~arcsec$',color='w',ha='center',va='bottom',fontsize=16)
plt.subplots_adjust(left=.005,right=.995,top=.995,bottom=.005,wspace=.015,hspace=.015); fig.savefig('plots/ic2423_galaxies_vs_sdss.png',dpi=200); print('saved')
