import glob,numpy as np,astropy.units as u; from astropy.io import fits; from astropy.wcs import WCS; from astropy.coordinates import SkyCoord
for d in ('NGC 7293','NGC 1999','IC 1472'):
    f=sorted(x for x in glob.glob('/Volumes/Jiamu12/asiair_data/Dec_13_2026/**/Light_*.fit',recursive=True) if d in x)
    if f: h=fits.getheader(f[len(f)//2]); print(d,len(f),{k:h.get(k) for k in ('EXPTIME','EXPOSURE','GAIN','OFFSET','SET-TEMP','CCD-TEMP','FILTER','FOCALLEN','ROTATANG','FOCUSPOS','XBINNING','DATE-OBS')})
h=fits.getheader('ngc1999/ngc1999_newflat.fits'); w=WCS(h,naxis=2); s=w.proj_plane_pixel_scales()[0].to(u.arcsec).value; print('scale %.3f arcsec/px, field %.2f x %.2f deg'%(s,6248*s/3600,4176*s/3600))
c=w.pixel_to_world(3000,2000); n=w.pixel_to_world(3000,2100); print('picture up direction, position angle %.1f deg'%c.position_angle(n).deg)
a=SkyCoord('3h29m10s +31d21m'); b=SkyCoord('3h44m34s +32d10m'); print('NGC 1333 to IC 348 %.2f deg'%a.separation(b).deg)
