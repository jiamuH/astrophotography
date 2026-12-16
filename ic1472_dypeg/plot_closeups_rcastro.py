"""Galaxy close-ups after RC-Astro (sharpened by BlurXTerminator, noise reduced by NoiseXTerminator), same areas and same brightness scale as plots/galaxies_closeups.png
-> plots/galaxies_closeups_rcastro.png. Run finish_field.py once first (it writes rcastro/1_sharp.fits and 2_denoised.fits).
Option: --grain (fraction of the removed noise put back, default 0.15), --sdss (put the same patch from the Sloan Digital Sky Survey beside each galaxy -> plots/galaxies_vs_sdss.png)"""
import sys,io,os,re,urllib.parse,urllib.request,argparse,contextlib,numpy as np
ap=argparse.ArgumentParser(); ap.add_argument('--grain',type=float,default=.15); ap.add_argument('--sdss',action='store_true'); o=ap.parse_args(); sys.argv=sys.argv[:1]
from astropy.io import fits
with contextlib.redirect_stdout(io.StringIO()): import plot_galaxies as g
plt=g.plt; yy,xx=np.where(g.cov); Y0,X0=yy.min()*2,xx.min()*2; FULL,PED=100000.,300.   # same crop and scaling as finish_field.py
den,sha=(fits.open('rcastro/%s.fits'%n,memmap=True)[0].data for n in ('2_denoised','1_sharp')); ny,nx=den.shape[1:]
def sdss(n,i,j,R):   # same centre and width as our cutout, north up; downloaded once
    f='surveys/sdss_%s.jpg'%re.sub(r'[^A-Za-z0-9]+','_',n).strip('_'); W=2*R+1; ra,de=g.w.all_pix2world(j,i,0)
    if not os.path.exists(f): urllib.request.urlretrieve('https://alasky.cds.unistra.fr/hips-image-services/hips2fits?'+urllib.parse.urlencode(dict(hips='CDS/P/SDSS9/color',ra=float(ra),dec=float(de),fov=W*g.SC/3600,width=900,height=900,projection='TAN',format='jpg')),f)
    return plt.imread(f)
fig,ax=plt.subplots(3,6,figsize=(30,15)) if o.sdss else plt.subplots(3,3,figsize=(15,15)); every=ax; ax=ax[:,::2] if o.sdss else ax
for a,(n,ra,de,d,r,pa,zz) in zip(ax.flat,g.L):
    x,y=map(float,g.w.all_world2pix(ra,de,0)); R=int(max(1.25*d,2.)*60/g.SC/1.2); i,j=int(round(y)),int(round(x)); I,J=i-Y0,j-X0
    assert R<=I<ny-R and R<=J<nx-R,n
    s0=g.stamp(x,y,R,1.1)*g.bal[:,None,None]; m=s0.mean(0); s=1.4826*np.median(abs(m-np.median(m)))   # noise of the original panel sets the brightness scale
    c=(slice(None),slice(I-R,I+R+1),slice(J-R,J+R+1)); t=den[c].astype('f4'); t=((1-o.grain)*t+o.grain*sha[c].astype('f4'))*FULL-PED; t-=np.median(t,(1,2))[:,None,None]
    m=t.mean(0); n1=1.4826*np.median(abs(m-np.median(m))); k=np.s_[R-6:R+7,R-6:R+7]; print('%-16s background noise %.2f -> %.2f counts; light within 13 pixels of the centre, after/before: %.2f'%(n,s,n1,m[k].sum()/(s0.mean(0)-np.median(s0.mean(0)))[k].sum()))
    with np.errstate(all='ignore'): q=g.rgb(t,-3*s,3.5*s,90*s)
    a.imshow(q,origin='lower',interpolation='bicubic'); a.set_xticks([]); a.set_yticks([]); a.text(.04,.96,r'$\rm %s$'%n,transform=a.transAxes,color='w',va='top',fontsize=24); l=60/g.SC; q=2*R
    if zz: a.text(.04,.87,r'$z=%.4f$'%zz,transform=a.transAxes,color='w',va='top',fontsize=18)
    a.plot([.95*q-l,.95*q],[.06*q]*2,color='w',lw=3); a.text(.95*q-l/2,.08*q,r'$\rm 1~arcmin$',color='w',ha='center',va='bottom',fontsize=16)
    if o.sdss:
        b=every.flat[2*list(ax.flat).index(a)+1]; b.imshow(sdss(n,i,j,R),extent=(-.5,q+.5,-.5,q+.5)); b.set_xticks([]); b.set_yticks([]); b.plot([.95*q-l,.95*q],[.06*q]*2,color='w',lw=3); b.set_xlim(a.get_xlim()); b.set_ylim(a.get_ylim())
        for v,m in ((a,r'FC{-}60CB~(60~mm)'),(b,r'SDSS~(2.5~m)')): v.text(.04,.04,r'$\rm %s$'%m,transform=v.transAxes,color='#ffd34d',va='bottom',fontsize=20)
plt.subplots_adjust(left=.005,right=.995,top=.995,bottom=.005,wspace=.015,hspace=.015); P='plots/galaxies_vs_sdss.png' if o.sdss else 'plots/galaxies_closeups_rcastro.png'; fig.savefig(P,dpi=200); print('saved',P)
