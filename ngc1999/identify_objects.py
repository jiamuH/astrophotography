"""SIMBAD entries near chosen positions of plots/ngc1999_full.png (positions in the 2361-pixel-wide view)."""
import subprocess; from astropy.wcs import WCS; from astropy.io import fits
w=WCS(fits.getheader('ngc1999_stack.fits'),naxis=2); k=6168/2361
P={'small nebula A':(1124,516,1.5),'small nebula B':(1155,612,1.5),'fuzzy patch lower right':(2062,1397,1.5),'edge-on lower right':(1921,1335,1.2),'patch lower left':(655,1440,1.2),'patch mid':(935,1068,1.2),'patch left':(230,704,1.2),'red arc':(1270,560,2),
 'star iota':(1221,225,.4),'star pair':(1299,271,.4),'star right':(2000,990,.4),'star low':(871,1202,.4),'star left':(811,779,.4),'star a':(1059,371,.4),'star b':(901,322,.4),'star c':(2002,584,.4),'star d':(2277,1016,.4),'star e':(1618,892,.4),'star f':(160,1090,.4),'star g':(1049,87,.4),'star h':(1102,61,.4)}
for n,(x,y,r) in P.items():
    c=w.pixel_to_world(x*k+40,y*k+40); u='https://simbad.cfa.harvard.edu/simbad/sim-coo?Coord=%.5f%+.5f&CooFrame=ICRS&CooEpoch=2000&CooEqui=2000&Radius=%s&Radius.unit=arcmin&output.format=ASCII&output.max=200&list.idopt=CATLIST'%(c.ra.deg,c.dec.deg,r)
    o=subprocess.run(['curl','-s','-m','20',u.replace('+','%2B')],capture_output=True,text=True).stdout; L=[l for l in o.split('\n') if l[:1].isdigit() and '|' in l]
    if 'star' in n: L=L[:3]
    else: L=[l for l in L if any(t in l.split('|')[3].strip() for t in ('G','Neb','RNe','HII','ISM','HH','cor','MoC','Cl*','EmO','Cld','DNe','bub','Or*','AGN','LSB','GiG'))][:9]
    print('==',n,c.to_string('hmsdms',precision=0),len(L) or o[:150].replace('\n',' ')); [print('   ',l[:150]) for l in L]
