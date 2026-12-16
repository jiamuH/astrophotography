"""Colour strength (largest minus smallest channel, and the same divided by the largest) in a few regions. Usage: python3 check_colour.py picture.png ..."""
import sys,numpy as np; from PIL import Image; Image.MAX_IMAGE_PIXELS=None
reg={'Orion red':(3100,30,3600,230),'Orion blue-purple rim':(2900,300,3500,480),'blue below iota':(3250,750,3650,950),'arc at NGC 1999':(2900,1940,3050,2100),'blue dust above it':(3050,1830,3200,1930),'red streak':(3250,1400,3450,1520),'left dust':(600,2150,1000,2400)}
for f in sys.argv[1:]:
    p=np.asarray(Image.open(f).convert('RGB')).astype(float); print(f.split('/')[-1])
    for n,(a,b,c,d) in reg.items(): q=np.median(p[b:d,a:c].reshape(-1,3),0); print('   %-22s RGB %s  colour %.0f  relative %.2f'%(n,q.astype(int),np.ptp(q),np.ptp(q)/q.max()))
