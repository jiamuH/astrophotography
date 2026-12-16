"""V1643 Ori: best sine half-range at each trial period, each night separately and both together, compared with steady stars of similar brightness."""
import sys,subprocess,numpy as np
code="import sys,numpy as np; n=sys.argv[1]; sys.argv=['x','--night',n]\nfrom lightcurve import *\nnp.savez('all_night'+n+'.npz',t=T,y=E[1][0][ok],ids=ids,G=G,col=col,vari=vari,ra=z['cat'][:,0],de=z['cat'][:,1],bjd0=bjd[0])"
F=[]
for n in '12': subprocess.run([sys.executable,'-W','ignore','-c',code,n],check=True,capture_output=True); F.append(np.load('all_night%s.npz'%n))
v=[l.split('\t') for l in open('vsx.tsv') if l.startswith('V1643 Ori')][0]; a=F[0]; j=np.argmin(np.hypot(a['ra']-float(v[1]),a['de']-float(v[2]))); print('Gaia G %.2f colour %.2f'%(a['G'][j],a['col'][j]))
D=(F[1]['bjd0']-a['bjd0'])*24; P=np.geomspace(.4,6,400)
def clean(f,i): y=f['y'][:,i]; y=y-np.nanmedian(y); s=1.4826*np.nanmedian(abs(y)); return np.where(abs(y)<5*s,y,np.nan)
def amp(i,nights,P):
    t=np.concatenate([F[n]['t']+D*n for n in nights]); k=np.concatenate([np.full(len(F[n]['t']),n) for n in nights]); y=np.concatenate([clean(F[n],i) for n in nights]); g=np.isfinite(y)
    if g.mean()<.8: return np.full(len(P),np.nan)
    o=[]
    for p in P: B=np.column_stack([k==n for n in nights]+[np.sin(2*np.pi*t/p),np.cos(2*np.pi*t/p)]).astype(float)[g]; o.append(np.hypot(*np.linalg.lstsq(B,y[g],rcond=None)[0][-2:]))
    return np.array(o)
sim=[i for i in np.where((abs(a['G']-a['G'][j])<.7)&~a['vari'])[0] if i!=j]; Q=P[P<3]
for nights in ((0,),(1,),(0,1)):
    x=amp(j,nights,Q); S=np.array([np.nanmax(amp(i,nights,Q[::4])) for i in sim]); S=S[np.isfinite(S)]; k=np.argmax(x)
    print('nights',[n+1 for n in nights],'largest half-range %.4f mag at %.2f h; %d steady stars: median %.4f, 95%% below %.4f, as large: %d'%(x[k],Q[k],len(S),np.median(S),np.percentile(S,95),(S>=x[k]).sum()))
