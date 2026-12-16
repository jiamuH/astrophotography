"""Typical picture colour in dark areas, stars excluded: share of the picture that is greenish or nearly black."""
import sys,numpy as np; from PIL import Image; Image.MAX_IMAGE_PIXELS=None
for n in ('full','halpha_full'):
    p=np.asarray(Image.open('plots/ngc1999_%s.png'%n)).astype(float); H,W=[v//32 for v in p.shape[:2]]; b=np.median(p[:H*32,:W*32].reshape(H,32,W,32,3).transpose(0,2,1,3,4).reshape(H,W,-1,3),2); e=b[...,1]-(b[...,0]+b[...,2])/2; L=b.mean(2)
    g=b[...,1]-b[...,0]; D=L<np.median(L); print(n,'| dark half: green minus red median %.1f, 95th percentile %.1f'%(np.median(g[D]),np.percentile(g[D],95)),'| green above the red-blue average: median %.1f, 95th percentile %.1f, share above 2 levels %.0f%% | brightness percentiles 1/5/25/50/75: %s | right eighth: %.0f, left eighth: %.0f'%(np.median(e),np.percentile(e,95),100*(e>2).mean(),np.percentile(L,(1,5,25,50,75)).round(),np.median(L[:,-W//8:]),np.median(L[:,:W//8])))
