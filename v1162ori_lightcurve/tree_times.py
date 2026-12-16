"""When did the trees cover each part of the NGC 1999 field? Times are local (PST)."""
import numpy as np
z=np.load('photometry.npz'); F=z['flux'][:,:,1,1]; G=z['cat'][:,2]; d=z['date']; n=len(F); ra,de=z['cat'][:,:2].T
base=np.nanmedian(F[380:430],0); s=(G<11.5)&np.isfinite(F[380:430]).all(0)&(base>0); R=np.nan_to_num(F[:,s]/base[s]); ra,de=ra[s],de[s]
loc=lambda i:'%d:%s (frame %d)'%(int(d[i][11:13])-8,d[i][14:19],i+1)
b=(R<.7).mean(1)
for f in (.02,.1,.5,.9,.99): i=next((i for i in range(420,n-2) if (b[i:i+3]>=f).all()),None); print('%3.0f%% of stars blocked: %s'%(100*f,loc(i) if i is not None else 'never'))
for nm,x,y in (('V1162 Ori',83.0082,-7.2570),('NGC 1999',84.1054,-6.7150)):
    k=np.argsort(np.hypot((ra-x)*np.cos(np.radians(y)),de-y))[:8]; q=(R[:,k]<.7).mean(1); i=next(i for i in range(420,n-2) if (q[i:i+3]>=.25).all()); j=next(i for i in range(420,n-2) if (q[i:i+3]>=.9).all()); print(nm,'starts',loc(i),'fully',loc(j))
print('first frame',loc(0),'last',loc(n-1))
