"""Is the bright R point robust? Test aperture size, frame halves and glare from TYC 1239-50-1, per channel."""
import numpy as np, gaia_calibration as g
m=g.m; col={'B':2,'G':1,'R':0}; Gm=np.array([s[2] for s in g.STARS]); rr=np.hypot(m.x[m.Q]-m.x[m.T],m.y[m.Q]-m.y[m.T]); th=np.arctan2(m.y[m.Q]-m.y[m.T],m.x[m.Q]-m.x[m.T])
syn={ch:np.array([g.synth(s[4],g.response(ch,0)) for s in g.STARS]) for ch in 'BGR'}; pred={ch:g.synth(g.QSPEC,g.response(ch,0)) for ch in 'BGR'}
P=np.array(m.P)[:800]
def mag(im,ch,r,glare=False):
    f=np.array([m.phot(im,s[0],s[1],r) for s in g.STARS]); k=(Gm<15.5)&(f>0); zp=np.median(syn[ch][k]+2.5*np.log10(f[k]))
    bl=np.array([m.phot(im,a,b,r) for a,b in P]); b0=np.median(bl); sg=1.4826*np.median(abs(bl-b0)); q=m.phot(im,m.x[m.Q],m.y[m.Q],r)-b0
    ring=np.array([m.phot(im,m.x[m.T]+rr*np.cos(th+t),m.y[m.T]+rr*np.sin(th+t),r) for t in np.linspace(.6,2*np.pi-.6,16)])-b0
    if glare: q-=np.median(ring)
    return zp-2.5*np.log10(q),1.0857*sg/q,np.median(ring)/sg
for ch in 'BGR':
    for r in (1.5,2.,2.5,3.):
        a=mag(m.full[col[ch]],ch,r); b=mag(m.full[col[ch]],ch,r,True); print('%s radius %.1f: %.2f +/- %.2f (minus prediction %+.2f); glare at that distance %.1f sigma; glare removed %.2f (%+.2f)'%(ch,r,a[0],a[1],a[0]-pred[ch],a[2],b[0],b[0]-pred[ch]))
    for n,i in (('first 7 frames',np.arange(7)),('last 7 frames',np.arange(7,14))): a=mag(m.combine(i)[col[ch]],ch,2.,True); print('   %s: %.2f +/- %.2f'%(n,a[0],a[1]))
