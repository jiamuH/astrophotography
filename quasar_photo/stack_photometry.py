"""Calibrate the B, G, R stack fluxes to AB magnitudes using Pan-STARRS stars in the field."""
import contextlib, io, numpy as np
from astropy.table import Table
from stack_frames import half
with contextlib.redirect_stdout(io.StringIO()): import measure_stack as m
PS_WAVE=np.array([0.4866,0.6215,0.7545])          # Pan-STARRS g, r, i effective wavelengths [micron]
def run(verbose=True):
    t=Table.read('panstarrs.csv',format='ascii.csv'); mags=np.array([t[b+'MeanPSFMag'] for b in 'gri'],float).T
    x,y=half(m.w,np.array(t['raMean']),np.array(t['decMean']),inv=True); x=x-m.ox+m.sh[0]; y=y-m.oy+m.sh[1]
    near=np.array([np.sort(np.hypot(m.x-a,m.y-b))[1] for a,b in zip(x,y)])
    k=(x>25)&(x<574)&(y>25)&(y<574)&(near>8)&(mags>10).all(1)&(mags[:,1]<16.5)&(np.hypot(x-m.qx,y-m.qy)>20); x,y,mags=x[k],y[k],mags[k]
    interp=lambda M,l: np.array([np.interp(np.log(l),np.log(PS_WAVE),v) if l>=PS_WAVE[0] else v[0]+(v[0]-v[1])*(np.log(PS_WAVE[0]/l)/np.log(PS_WAVE[1]/PS_WAVE[0])) for v in M])
    out={}; col=mags[:,0]-mags[:,2]
    for name,c in (('B',2),('G',1),('R',0)):
        F,sg,_,_=m.analyse(m.full[c]); f=np.array([m.phot(m.full[c],a,b) for a,b in zip(x,y)]); inst=-2.5*np.log10(np.where(f>0,f,np.nan)); best=None
        for l in np.arange(.40,.75,.002):         # wavelength at which the star colour term vanishes
            d=interp(mags,l)-inst; g=np.isfinite(d); 
            for _ in range(4): p=np.polyfit(col[g],d[g],1); r=d-np.polyval(p,col); g=np.isfinite(d)&(abs(r)<3*1.4826*np.nanmedian(abs(r[g])))
            if best is None or abs(p[0])<abs(best[1]): best=(l,p[0],np.median(d[g]),1.4826*np.median(abs(d[g]-np.median(d[g]))),g.sum())
        l,slope,zp,sc,n=best; mag=zp-2.5*np.log10(F[m.Q]); err=np.hypot(1.0857*sg/F[m.Q],sc/np.sqrt(n))
        out[name]=(l,mag,err)
        if verbose: print('%s: effective wavelength %.3f micron, quasar AB mag %.2f +/- %.2f, star scatter %.3f mag, %d stars, residual colour slope %.3f'%(name,l,mag,err,sc,n,slope))
    return out
if __name__=='__main__': run()
