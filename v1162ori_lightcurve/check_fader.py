"""Is Gaia DR3 3016449200924716032 (G 11.1) really fading? Compares with neighbours, colours, apertures, focus, position and sky."""
import sys; sys.argv=['x']
from lightcurve import *
print('--- fader'); S=3016449200924716032; j=np.where(ids==S)[0][0]; B_=np.where(ids==next(int(l.split('\t')[0]) for l in open('gaia_stars.tsv') if l.startswith('3016') and abs(float(l.split('\t')[1])-84.3)<0) if False else ids==S)[0]
print('RA %.5f Dec %.5f G %.2f colour %.2f Gaia variable flag %s used as comparison %s pixel %s'%(*z['cat'][j,:2],G[j],col[j],vari[j],use[j],ref[j].round(1)))
tr=[mag[:,:,c]-E[c][0] for c in range(3)]; rad=list(z['radii'])
def lc(i,c=1,a=m): v=(-2.5*np.log10(np.where(z['flux'][:,i,c,a]>0,z['flux'][:,i,c,a],np.nan))-tr[c][:,i])[ok]; v=v-np.nanmedian(v); s=1.4826*np.nanmedian(abs(v)); return np.where(abs(v)<5*s,v,np.nan)
def slope(v):
    g=np.isfinite(v); A=np.column_stack([np.ones(g.sum()),T[g]]); c,*_=np.linalg.lstsq(A,v[g],rcond=None); r=v[g]-A@c; blk=[r[k_:k_+15].mean() for k_ in range(0,len(r)-14,15)]; return c[1],np.std(blk)*15**.5/np.sqrt(len(r))/T[g].std()
for c,nm in ((2,'blue'),(1,'green'),(0,'red')): print('%-5s slope %.4f +/- %.4f mag/h'%(nm,*slope(lc(j,c))))
for a,r_ in enumerate(rad): print('  aperture radius %d: slope %.4f +/- %.4f'%(r_,*slope(lc(j,1,a))))
sim=[i for i in np.where(np.isfinite(mag[ok][:,:,1]).mean(0)>.95)[0] if abs(G[i]-G[j])<.5 and col[i]<1.6 and i!=j]; sl=np.array([slope(lc(i))[0] for i in sim]); print('%d stars of similar brightness: slope median %.4f, scatter %.4f (robust %.4f), steeper than target: %d'%(len(sl),np.median(sl),sl.std(),1.4826*np.median(abs(sl-np.median(sl))),(abs(sl)>=abs(slope(lc(j))[0])).sum()))
d_=np.hypot(*(ref-ref[j]).T); print('nearest stars:'); 
for i in [i for i in np.argsort(d_) if np.isfinite(d_[i]) and i!=j][:12]: print('   %4.0f px  G %.2f col %.2f slope %.4f +/- %.4f'%(d_[i],G[i],col[i],*slope(lc(i))))
v=lc(j); g=np.isfinite(v); p_=xy[ok][:,j]; w=z['width'][ok][:,j]; sk=z['sky'][ok][:,j,1]
def part(X,nm):
    A=np.column_stack([np.ones(g.sum()),T[g]]+[x[g]-np.nanmean(x[g]) for x in X]); A=np.where(np.isfinite(A),A,0); c=np.linalg.lstsq(A,v[g],rcond=None)[0]; print('  slope after also fitting %-28s %.4f, scatter %.4f'%(nm,c[1],(v[g]-A@c).std()))
part([],'nothing'); part([p_[:,0],p_[:,1]],'position'); part([p_[:,0],p_[:,1],p_[:,0]**2,p_[:,1]**2,p_[:,0]*p_[:,1]],'position squared'); part([w],'star width'); part([sk],'sky level')
print('position drift over night x %.1f y %.1f px; width first/last third %.2f %.2f; sky %.1f %.1f'%(np.polyfit(T,p_[:,0],1)[0]*3,np.polyfit(T,p_[:,1],1)[0]*3,np.nanmean(w[:140]),np.nanmean(w[-140:]),np.nanmean(sk[:140]),np.nanmean(sk[-140:])))
print('10 equal time bins:',[round(float(np.nanmean(q)),3) for q in np.array_split(v,10)])
