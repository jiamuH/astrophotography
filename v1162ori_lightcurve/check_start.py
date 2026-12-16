"""Why does the steady star look faint in the first frames of night 2? Star size, peak counts (full scale 65535) and offsets frame by frame."""
import sys; sys.argv=['x','--night','2']
from lightcurve import *
print('--- start'); R1=E[1][0]; d=R1-np.nanmedian(R1[ok][15:],0); w=np.nanmedian(z['width'][:,use],1)
print('frame  width | steady: peak offset | V1162 peak | V1643 peak offset | BF Ori')
j3=np.where(ids==3016516610434284672)[0][0]
for i in list(range(0,20))+[40,80,120,160]: print('%3d %.2f | %6.0f %+.3f | %6.0f | %6.0f %+.3f | kept %s'%(i+1,w[i],peak[i,check],d[i,check],peak[i,k],peak[i,j3],d[i,j3],ok[i]))
e=np.nanmean(d[:12],0)-0; mx=np.nanmedian(peak[:12],0)
for lo,hi in ((0,5000),(5000,15000),(15000,30000),(30000,45000),(45000,60000),(60000,70000)):
    q=(mx>=lo)&(mx<hi)&~vari&np.isfinite(e); print('stars with peak %5d-%5d in the first 12 frames: %3d, median offset %+.3f, scatter %.3f'%(lo,hi,q.sum(),np.median(e[q]) if q.any() else np.nan,1.4826*np.median(abs(e[q]-np.median(e[q]))) if q.any() else np.nan))
n_=[i for i in np.argsort(np.hypot(*(ref-ref[check]).T)) if np.isfinite(e[i])][:8]; print('steady star at pixel',ref[check].round(),'; nearest stars (distance, G, offset):',[(round(float(np.hypot(*(ref[i]-ref[check])))),round(float(G[i]),1),round(float(e[i]),3)) for i in n_])
