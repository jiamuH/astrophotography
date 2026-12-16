"""Brightness across NGC 7497 (perpendicular to the disk) in each processing step, to find where the dark rim starts"""
import numpy as np; from astropy.io import fits; from scipy.ndimage import gaussian_filter,map_coordinates
g=lambda f:fits.getdata('rcastro/%s.fits'%f,memmap=True)
n=fits.getheader('rcastro/0_linear.fits'); H=n['NAXIS2']; cx,cy=int(.505*6898)-10,H-1-(int(.195*5198)+5); d=np.arange(-90,91,10); a=np.arange(-12,13,3)
u=np.array([.80,.60]); v=np.array([.60,-.80])   # across and along the disk, x and y up
print('offset       ',*['%6d'%k for k in d])
for f in ('0_linear','1_sharp','2_denoised','3_starless'):
    q=np.array(g(f)[:,cy-200:cy+200,cx-200:cx+200]).astype('f4').mean(0)*1e5-300; q=gaussian_filter(q,3); x=200+d[:,None]*u[0]+a*v[0]; y=200+d[:,None]*u[1]+a*v[1]; print('%-13s'%f,*['%6.1f'%k for k in np.median(map_coordinates(q,[y,x],order=1),1)])
from PIL import Image; Image.MAX_IMAGE_PIXELS=None; p=np.asarray(Image.open('plots/field_rcastro.png').convert('L')).astype('f4')[::-1][cy-200:cy+200,cx-200:cx+200]; print('%-13s'%'picture',*['%6.0f'%k for k in np.median(map_coordinates(gaussian_filter(p,3),[y,x],order=1),1)])
