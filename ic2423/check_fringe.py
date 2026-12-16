"""Remaining offset of red and blue against green after correction, by distance from the centre (radial component) and by quadrant."""
import numpy as np; from astropy.io import fits; from scipy.ndimage import maximum_filter
im=fits.getdata('rcastro/0_linear.fits').astype('f4')*100000-300; ny,nx=im.shape[1:]; g=im[1]; m=(g==maximum_filter(g,25))&(g>1500)&(g<20000); Y,X=np.mgrid[-5:6,-5:6]; R=[]
for y,x in zip(*np.where(m)):
    if not(20<y<ny-20 and 20<x<nx-20): continue
    c=[]
    for q in range(3): t=im[q,y-5:y+6,x-5:x+6]; t=(t-np.median(im[q,y-12:y+13,x-12:x+13])).clip(0)*(np.hypot(X,Y)<5); c+=[(t*X).sum()/t.sum(),(t*Y).sum()/t.sum()]
    R.append([x-nx/2,y-ny/2,c[0]-c[2],c[1]-c[3],c[4]-c[2],c[5]-c[3]])
R=np.array(R); r=np.hypot(R[:,0],R[:,1]); u=R[:,:2]/r[:,None]
for a,b in ((0,800),(800,1600),(1600,2400),(2400,3000),(3000,3800)): k=(r>=a)&(r<b); print(a,b,k.sum(),'radial red %.3f blue %.3f'%(np.median((R[k,2:4]*u[k]).sum(1)),np.median((R[k,4:6]*u[k]).sum(1))))
for sx in (-1,1):
    for sy in (-1,1): k=(R[:,0]*sx>1500)&(R[:,1]*sy>900); print('corner',sx,sy,k.sum(),np.round(np.median(R[k,2:],0),2))
