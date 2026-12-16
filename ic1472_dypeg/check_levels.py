"""Compare sky levels and star sizes of two finished pictures."""
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
for n in ('field_rcastro_dark','field_rcastro'):
    a=np.asarray(Image.open('plots/%s.png'%n).convert('L')); h,w=a.shape; c=a[h//3:2*h//3,w//4:3*w//4]
    print(n,a.shape,'percentiles 0.1,1,50,99:',np.percentile(c,[.1,1,50,99]),'pure black %.3f%%'%(100*(c==0).mean()),'pixels above 100: %.2f%%'%(100*(c>100).mean()))
    im=Image.open('plots/%s.png'%n); im.resize((w//4,h//4),3).save('plots/check_%s_small.png'%n); im.crop((2900,700,4300,1700)).save('plots/check_%s_crop.png'%n)
