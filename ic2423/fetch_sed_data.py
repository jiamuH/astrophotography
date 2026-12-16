"""Data for the OJ 287 spectral energy distribution: Gaia spectra of it and of field stars, Pan-STARRS and 2MASS photometry. Public positions only."""
import urllib.request as R,urllib.parse as P
RA,DE=133.70365,20.10851
def post(u,**k): return R.urlopen(u,P.urlencode(k).encode(),timeout=100).read().decode()
t=post('https://dc.g-vo.org/tap/sync',REQUEST='doQuery',LANG='ADQL',FORMAT='csv',MAXREC='2000',QUERY="SELECT source_id,ra,dec,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag,flux,flux_error FROM gdr3spec.withpos WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',%f,%f,0.45)) AND phot_g_mean_mag<15.6"%(RA,DE)); open('gaia_spectra.csv','w').write(t); print('Gaia spectra',t.count('\n'),'OJ 287 included','660820614442429056' in t); print(t[:300])
c=['raMean','decMean','nDetections']+[b+s for b in 'grizy' for s in ('MeanPSFMag','MeanPSFMagErr')]
q=P.urlencode([('ra',RA),('dec',DE),('radius',.45),('nDetections.gt',10),('iMeanPSFMag.lt',15.8),('iMeanPSFMag.gt',0),('pagesize',20000)]+[('columns','['+','.join(c)+']')]); t=R.urlopen('https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv?'+q,timeout=100).read().decode(); open('panstarrs.csv','w').write(t); print('Pan-STARRS',t.count('\n')); print(t[:200])
t=post('https://irsa.ipac.caltech.edu/TAP/sync',LANG='ADQL',FORMAT='csv',QUERY="SELECT ra,dec,j_m,j_cmsig,h_m,h_cmsig,k_m,k_cmsig,ph_qual,jdate FROM fp_psc WHERE CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',%f,%f,0.0015))=1"%(RA,DE)); open('twomass.csv','w').write(t); print(t)
