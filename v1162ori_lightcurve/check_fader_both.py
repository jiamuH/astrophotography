"""Does TYC 5333-24-1 (Gaia DR3 3016449200924716032, G 11.1) really vary? Slope in each night and change between nights, against similar stars. Usage: python3 check_fader_both.py --night 1|2"""
from lightcurve import *
print('--- fader, night',o.night); S=3016449200924716032; j=np.where(ids==S)[0][0]; tr=[mag[:,:,c]-E[c][0] for c in range(3)]; rad=list(z['radii']); nb=15 if o.night==1 else 6
print('RA %.5f Dec %.5f G %.2f colour %.2f, pixel %s, used as comparison %s, peak %.0f'%(*z['cat'][j,:2],G[j],col[j],ref[j].round(),use[j],np.nanmedian(peak[ok][:,j])))
def lc(i,c=1,a=m):
    f=z['flux'][:,i,c,a]; v=(-2.5*np.log10(np.where(f>0,f,np.nan))-tr[c][:,i])[ok]; v=v-np.nanmedian(v); s=1.4826*np.nanmedian(abs(v)); return np.where(abs(v)<5*s,v,np.nan)
def slope(v):
    g=np.isfinite(v); A=np.column_stack([np.ones(g.sum()),T[g]]); c=np.linalg.lstsq(A,v[g],rcond=None)[0]; r=v[g]-A@c; b=[r[q:q+nb].mean() for q in range(0,len(r)-nb+1,nb)]; return c[1],np.std(b)*nb**.5/len(r)**.5/T[g].std()
for c,n in ((2,'blue'),(1,'green'),(0,'red')): print('%-5s slope %+.4f +/- %.4f mag per hour'%(n,*slope(lc(j,c))))
print('green slope by aperture radius:',' '.join('%d: %+.4f'%(r_,slope(lc(j,1,a))[0]) for a,r_ in enumerate(rad)))
sim=[i for i in np.where(np.isfinite(mag[ok][:,:,1]).mean(0)>.95)[0] if abs(G[i]-G[j])<.5 and col[i]<1.6 and i!=j and not vari[i]]; sl=np.array([slope(lc(i))[0] for i in sim]); s0=slope(lc(j))[0]
print('%d similar stars: median %+.4f, scatter %.4f; as steep as the target: %d'%(len(sl),np.median(sl),1.4826*np.median(abs(sl-np.median(sl))),(abs(sl)>=abs(s0)).sum())); v=lc(j); print('ten equal time steps:',' '.join('%+.3f'%np.nanmean(q) for q in np.array_split(v,10)))
p_=xy[ok][:,j]; print('star position, first to last tenth: x %.1f to %.1f, y %.1f to %.1f'%(np.nanmedian(p_[:len(p_)//10,0]),np.nanmedian(p_[-len(p_)//10:,0]),np.nanmedian(p_[:len(p_)//10,1]),np.nanmedian(p_[-len(p_)//10:,1])))
