"""NGC/IC objects and bright stars near OJ 287, with OJ 287 and IL Cnc margins to the field edge."""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from check_targets import *
o=SkyCoord('08 54 48.9 +20 06 31',unit=('hourangle','deg')); il=SkyCoord(133.96455,20.0607,unit='deg'); rows=[]
for r in q('VII/118/ngc2000',o,1.3,'Name,Type,_RA.icrs,_DE.icrs,mag'): 
    try: rows.append(('NGC/IC '+r[0].strip(),r[1].strip(),r[4].strip(),SkyCoord(float(r[2]),float(r[3]),unit='deg')))
    except Exception as e: print(r,e)
for r in q('I/239/hip_main',o,1.3,'HIP,HD,_RA.icrs,_DE.icrs,Vmag'):
    try:
        if float(r[4])<7.5: rows.append(('HIP '+r[0].strip()+' HD '+r[1].strip(),'star',r[4].strip(),SkyCoord(float(r[2]),float(r[3]),unit='deg')))
    except Exception as e: print(r,e)
for n,ty,mg,c in sorted(rows,key=lambda r:r[3].separation(o)): print('%-24s %-5s mag %-5s %s  OJ 287 %.0f arcmin, IL Cnc %.0f arcmin'%(n,ty,mg,c.to_string('hmsdms',precision=0),c.separation(o).arcmin,c.separation(il).arcmin))
