"""Calibrate the B, G, R stack fluxes with Gaia DR3 spectra of field stars passed through the camera response curves."""
import ast, json, contextlib, io, numpy as np
from astropy.table import Table
import astropy.units as u
from dust_extinction.parameter_averages import F99
from stack_frames import half
with contextlib.redirect_stdout(io.StringIO()): import measure_stack as m
GRID=np.arange(4000.,10000.,10.); AB=3631e-23; trap=np.trapezoid
PSW=np.array([7545.,8679.,9633.])
resp={c['channel'][0]:np.array([c['wavelength']['value'],c['values']['value']]) for c in json.load(open('sony_imx571_response.json'))}
def response(ch,tail):
    """Published curve to 0.70 micron, then `tail` times a straight decline to zero at 1.0 micron (tail=0: hard cut at 0.70)."""
    w,r=resp[ch]; o=np.argsort(w); w,r=w[o]*10,r[o].clip(0); out=np.interp(GRID,w,r,left=0,right=0); end=resp['R'][1][np.argmax(resp['R'][0])]
    k=GRID>w[-1]; out[k]=tail*end*(1-(GRID[k]-w[-1])/(10000-w[-1])); return out
def synth(f,r): return -2.5*np.log10(trap(f*GRID*r,GRID)/trap(r/GRID,GRID)/2.998e18/AB)
def ps_flam(mags): return AB*10**(-.4*np.asarray(mags))*2.998e18/PSW**2
def extend(w,f,izy):                     # add Pan-STARRS z and y points redward of the spectrum, tied to it with the i band
    p=ps_flam(izy); s=np.interp(PSW[0],w,f)/p[0]; return np.interp(GRID,np.r_[w,PSW[1:]],np.r_[f,p[1:]*s])
def load():
    t=Table.read('gaia_spectra.csv',format='ascii.csv'); ps=Table.read('panstarrs.csv',format='ascii.csv')
    x,y=half(m.w,np.array(t['ra']),np.array(t['dec']),inv=True); x=x-m.ox+m.sh[0]; y=y-m.oy+m.sh[1]; G=np.array(t['phot_g_mean_mag'],float)
    near=np.array([np.sort(np.hypot(m.x-a,m.y-b))[1] for a,b in zip(x,y)]); S=[]; pz=np.array([ps[b+'MeanPSFMag'] for b in 'izy'],float).T
    for i in np.where((x>25)&(x<574)&(y>25)&(y<574)&(near>8)&(G>12)&(np.hypot(x-m.qx,y-m.qy)>20))[0]:
        d=np.hypot((ps['raMean']-t['ra'][i])*np.cos(.3028),ps['decMean']-t['dec'][i])*3600; j=np.argmin(d)
        if d[j]>1.5 or (pz[j]<10).any(): continue
        S.append((x[i],y[i],G[i],t['phot_bp_mean_mag'][i]-t['phot_rp_mean_mag'][i],extend(np.arange(4000.,8001.,100.),np.array(ast.literal_eval(t['flux'][i]))*100,pz[j])))   # W/m2/nm -> erg/s/cm2/A
    return S
def quasar_spectrum():
    w,f,_,seg=np.loadtxt('published_spectrum.txt').T; k=(seg==0)&(w<7550); o=np.argsort(w[k],kind='stable'); w,f=w[k][o],f[k][o]*1e-17*F99(Rv=3.1).extinguish(w[k][o]/1e4*u.micron,Av=.45)
    b=np.array([f[abs(w-g)<=5].mean() if (abs(w-g)<=5).any() else np.nan for g in GRID]); g=np.isfinite(b)
    p=ps_flam([16.348,16.218,16.185]); return np.interp(GRID,np.r_[GRID[g],PSW],np.r_[b[g],p])
STARS=load(); QSPEC=quasar_spectrum()
FLUX={ch:np.array([m.phot(m.full[c],s[0],s[1]) for s in STARS]) for ch,c in (('B',2),('G',1),('R',0))}
def calibrate(ch,tail):
    c={'B':2,'G':1,'R':0}[ch]; r=response(ch,tail); Gm=np.array([s[2] for s in STARS]); col=np.array([s[3] for s in STARS],float); f=FLUX[ch]
    d=np.array([synth(s[4],r) for s in STARS])+2.5*np.log10(np.where(f>0,f,np.nan)); g=np.isfinite(d)&(Gm<16.3)
    for _ in range(6): p=np.polyfit(col[g],d[g],1); q=d-np.polyval(p,col); g=np.isfinite(d)&(Gm<16.3)&(abs(q)<3*1.4826*np.median(abs(q[g])))
    boot=np.random.default_rng(2); n=np.where(g)[0]; es=np.std([np.polyfit(col[i],d[i],1)[0] for i in (boot.choice(n,len(n)) for _ in range(400))])
    zp=np.median(d[g]); sc=1.4826*np.median(abs(d[g]-zp)); F,sg,_,bl=m.analyse(m.full[c])
    rr=np.hypot(m.x[m.Q]-m.x[m.T],m.y[m.Q]-m.y[m.T]); th=np.arctan2(m.y[m.Q]-m.y[m.T],m.x[m.Q]-m.x[m.T]); off=m.phot(m.full[c],m.x[m.Q],m.y[m.Q])-F[m.Q]
    ring=np.array([m.phot(m.full[c],m.x[m.T]+rr*np.cos(th+t),m.y[m.T]+rr*np.sin(th+t)) for t in np.linspace(.6,2*np.pi-.6,16)])-off
    fq=F[m.Q]-np.median(ring)            # remove the glare of TYC 1239-50-1, measured at the same distance from it
    sg=np.hypot(sg,1.2533*ring.std()/4)
    return dict(mag=zp-2.5*np.log10(fq),err=np.hypot(1.0857*sg/fq,sc/np.sqrt(len(n))),slope=p[0],eslope=es,scatter=sc,n=len(n),wave=trap(GRID*r,GRID)/trap(r,GRID)/1e4,pred=synth(QSPEC,r),magslope=np.polyfit(Gm[g],d[g],1)[0])
def run(verbose=True,tail=0.):
    out={}
    for ch in 'BGR':
        a=calibrate(ch,tail); out[ch]=(a['wave'],a['mag'],a['err'])
        if verbose: print('%s tail %.1f: quasar AB %.2f +/- %.2f | real spectrum predicts %.2f (difference %+.2f) | %d stars, scatter %.3f, slope with BP-RP %+.3f +/- %.3f, slope with G %+.3f'%(ch,tail,a['mag'],a['err'],a['pred'],a['mag']-a['pred'],a['n'],a['scatter'],a['slope'],a['eslope'],a['magslope']))
    return out
if __name__=='__main__':
    print(len(STARS),'stars with Gaia spectra')
    run()
