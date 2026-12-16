"""Galaxies in the IC 2423 field from SDSS (r < 17, extended), with redshifts where SDSS took a spectrum -> sdss_galaxies.csv"""
import urllib.request as R,urllib.parse as P
q="""SELECT p.objid,p.ra,p.dec,p.petroMag_r,p.petroR90_r,p.deVAB_r,p.deVPhi_r,s.z,s.class FROM PhotoObj p LEFT JOIN SpecObj s ON s.bestobjid=p.objid
WHERE p.type=3 AND p.clean=1 AND p.petroMag_r BETWEEN 8 AND 17 AND p.petroR90_r>4 AND p.ra BETWEEN 132.0 AND 136.2 AND p.dec BETWEEN 18.5 AND 21.8"""
t=R.urlopen('https://skyserver.sdss.org/dr18/SkyServerWS/SearchTools/SqlSearch?'+P.urlencode(dict(format='csv',cmd=q)),timeout=100).read().decode(); open('sdss_galaxies.csv','w').write(t); L=t.splitlines(); print(len(L)-2); print('\n'.join(L[:6]))
