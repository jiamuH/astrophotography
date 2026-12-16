"""OJ 287 spectra: SDSS (2005) and the Steward Observatory blazar programme (2008-2018, scaled by them to that night's V). steward() -> wavelength grid, fluxes [night, wavelength], V, dates"""
import glob,re,numpy as np; from astropy.io import fits
GRID=np.arange(4040.,7500.,4.)
def steward():
    F=[];D=[]
    for p in sorted(glob.glob('spectra/steward/*/*.fc.spec_*.fits')):
        h=fits.open(p)[0]; y=np.squeeze(h.data).astype(float); y=y if y.ndim==1 else y[0]; H=h.header; w=H['CRVAL1']+(np.arange(y.size)+1-H.get('CRPIX1',1))*H.get('CDELT1',H.get('CD1_1')); F.append(np.interp(GRID,w,y,left=np.nan,right=np.nan)); D.append(re.search(r'spec_(\d{6})',p)[1])
    F=np.array(F); f=np.nanmean(F[:,(GRID>5400)&(GRID<5600)],1); V=15-2.5*np.log10(f*5500**2/2.998e18*1e26/3.64); return GRID,F,V,np.array(D)
def sdss():
    t=fits.open('spectra/sdss.fits')[1].data; g=t['ivar']>0; return 10**t['loglam'][g],t['flux'][g]*1e-17,t['ivar'][g]
if __name__=='__main__':
    w,F,V,D=steward(); print(len(V),'spectra, V %.2f to %.2f'%(np.nanmin(V),np.nanmax(V)),'median %.2f'%np.nanmedian(V)); o=np.argsort(abs(V-15.32))[:10]; print([(D[i],round(V[i],2)) for i in o],'finite',np.isfinite(F[o]).all(1))
    a,b,_=sdss(); print('SDSS',a[0],a[-1],'V about %.2f'%(15-2.5*np.log10(b[(a>5400)&(a<5600)].mean()*5500**2/2.998e18*1e26/3.64)))
