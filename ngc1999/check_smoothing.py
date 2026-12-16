"""How much REAL structure does the noise reduction remove? Run it on night 1 only; whatever it removed that also shows in night 2 (independent noise) was real."""
import os,subprocess,numpy as np; from astropy.io import fits; from scipy.ndimage import gaussian_filter as G,maximum_filter
T=os.environ.get('WORK','rcastro')+'/'; m=40; L=lambda n:np.nan_to_num(fits.getdata(n).astype('f4'))[:,m:-m,m:-m]; A,B=L('ngc1999_newflat.fits'),L('ngc1999_night2.fits'); z=np.median(A,(1,2))[:,None,None]
fits.writeto(T+'smooth_in.fits',((A-z+200)/120000).clip(0,1),overwrite=True)
R=lambda n:fits.getdata('rcastro/%s.fits'%n).mean(0)*120000.-200; star=maximum_filter((R('2_denoised')-R('3_starless'))>1.5,13); ok=(~star).astype('f4')
reg={'around NGC 1999':np.s_[1500:2500,2600:3700],'below Orion':np.s_[900:1500,1500:4800]}
def band(x,a,b): f=lambda s:G(x*ok,s)/G(ok,s).clip(.05); return f(a)-f(b)
for d in ('0.85','0.6'):
    r=subprocess.run(['/Applications/RC-Astro/CLI/rc-astro','--no-banner','nxt',T+'smooth_in.fits','-o',T+'smooth_out.fits','--overwrite','--denoise',d],capture_output=True,text=True); assert r.returncode==0,r.stderr+r.stdout
    D=fits.getdata(T+'smooth_out.fits')[1]*120000.-200+z[1,0,0]
    for a,b in ((1.5,3),(3,6),(6,12),(12,25),(25,60)):
        p,q,s=band(A[1],a,b),band(D,a,b),band(B[1],a,b)
        for n,c in reg.items():
            k=ok[c]>0; u,v,w=p[c][k],q[c][k],s[c][k]; g=abs(w-np.median(w))<np.percentile(abs(w-np.median(w)),99); u,v,w=u[g],v[g],w[g]; real=np.cov(u,w)[0,1]; kept=np.cov(v,w)[0,1]
            print('strength %s  structure %4.1f-%d pixels  %-16s real structure %.4f counts, kept %.0f%%; total noise+structure before %.4f after %.4f'%(d,a,b,n,max(real,0)**.5,100*kept/real,u.std(),v.std()))
for f in ('smooth_in.fits','smooth_out.fits'): os.remove(T+f)
