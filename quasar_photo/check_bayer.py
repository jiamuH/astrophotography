"""Test the red/blue assignment: redder Gaia stars (larger BP-RP) must have a larger first/third channel flux ratio."""
import numpy as np
from scipy.stats import spearmanr
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()): import measure_stack as m
c=np.array([float(l.split('\t')[3]) if l.split('\t')[3].strip() else np.nan for l in open('gaia.tsv') if l[:1].isdigit()])
k=m.iso&(m.G>11)&(m.G<15.5)&np.isfinite(c)
r=np.array([m.phot(m.full[0],a,b)/m.phot(m.full[2],a,b) for a,b in zip(m.x[k],m.y[k])])
print('stars',k.sum(),'Spearman correlation of red/blue ratio with BP-RP: %.2f, p=%.1e'%spearmanr(c[k],r))
for lo,hi in ((.5,.9),(.9,1.2),(1.2,3)): q=(c[k]>=lo)&(c[k]<hi); print('BP-RP %.1f-%.1f: n=%d median red/blue %.2f'%(lo,hi,q.sum(),np.median(r[q])))
