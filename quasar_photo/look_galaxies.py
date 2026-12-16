"""Show close-ups of the candidate galaxies and print coordinates of given pixels."""
import warnings; warnings.filterwarnings('ignore')
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image
w=WCS(fits.getheader('IMG_3955.wcs'),naxis=2); im=Image.open('/Users/jiamuh/Downloads/IMG_3955.JPG').convert('RGB')
o=Image.new('RGB',(1640,820))
for k,(x,y) in enumerate([(1414,1434),(1231,1169),(2470,1983),(661,821),(2964,467),(1238,527),(1660,1453),(1539,1733)]):
    o.paste(im.crop((x-25,y-25,x+25,y+25)).resize((400,400),0),(410*(k%4),410*(k//4)))
o.save('/private/tmp/claude-501/s/512256174912/scratchpad/gal.png')
for p in [(205,578),(2282,16)]: print(p,*w.all_pix2world(*p,0))
print('NGC 1384 px',w.all_world2pix(54.80662385,15.81954709,0))
