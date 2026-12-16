"""Gaia DR3 stars from the ESA archive (bright over the whole frame, fainter near OJ 287) -> gaia_stars.tsv, and IL Cancri's entry in the AAVSO variable star index -> il_cnc_vsx.json"""
import urllib.request,urllib.parse
S='source_id,ra,dec,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag,phot_variable_flag'; out=[]
for r,d,R,c in ((134.08,20.12,2.1,'phot_g_mean_mag<12.5'),(133.85,20.10,.5,'phot_g_mean_mag BETWEEN 12.5 AND 16.5')):
    q='SELECT %s FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT(ra,dec),CIRCLE(%s,%s,%s)) AND %s'%(S,r,d,R,c); t=urllib.request.urlopen('https://gea.esac.esa.int/tap-server/tap/sync',urllib.parse.urlencode(dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=q)).encode(),timeout=90).read().decode().splitlines()[1:]; print(len(t)); out+=t
open('gaia_stars.tsv','w').write('\n'.join(l.replace('"','').replace(',','\t') for l in out)+'\n')
b=urllib.request.urlopen('https://vsx.aavso.org/index.php?view=api.object&ident=IL+Cnc&format=json',timeout=60).read().decode(); open('il_cnc_vsx.json','w').write(b); print(b)
