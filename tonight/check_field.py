"""Where DY Peg and the quasar land if the telescope is centred on IC 1472 (field 3.59 x 2.40 deg)."""
import subprocess,re,numpy as np; from astropy.coordinates import SkyCoord
o=subprocess.run(['curl','-s','https://simbad.cfa.harvard.edu/simbad/sim-id?Ident=IC+1472&output.format=ASCII'],capture_output=True,text=True).stdout
s=re.search(r'Coordinates\(ICRS,ep=J2000,eq=2000\): (\S+ \S+ \S+)\s+(\S+ \S+ \S+)',o); c=SkyCoord(s[1]+' '+s[2],unit=('hourangle','deg'))
for n,p in (('DY Peg',SkyCoord('23 08 51.2 +17 12 56',unit=('hourangle','deg'))),('quasar',SkyCoord(347.1902836,17.7639352,unit='deg'))):
    r=c.separation(p).deg; print('%s: %.1f arcmin from centre; smallest distance to an edge for any camera angle %.1f arcmin'%(n,r*60,(1.2-r)*60))
