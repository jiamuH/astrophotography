"""Look at target and ensemble in the test photometry."""
import numpy as np
z=np.load('photometry_test.npz'); k=np.where(z['ids']==3016425247889950080)[0][0]; f=z['flux']; G=z['cat'][:,2]
print('stars measured in first frame',np.isfinite(f[0,:,1,2]).sum())
good=(z['peak'][0]<50000)&(G<11.5)&np.isfinite(f[0,:,1,2])
for i in range(len(f)):
    print(z['date'][i][11:19],'solved',z['solved'][i],'target px',np.round(z['pos'][i,k],1),'peak',z['peak'][i,k],'G flux',np.round(f[i,k,1]),'width %.2f'%z['width'][i,k],'ensemble %.3f'%np.nanmedian(f[i,good,1,3]/f[0,good,1,3]),'n',np.isfinite(f[i,good,1,3]).sum())
