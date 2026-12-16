"""Known asteroids and comets near candidate positions, from the JPL small-body identification service (geocentric, so no site is sent).
  python3 -m pipeline.asteroids CANDIDATES.csv --time 2026-01-12T12:20 [--top 5] [--box 0.1]
Reads ra, dec and snr from a pipeline.difference candidates file (unflagged rows, highest S/N first) and lists bodies within --box degrees
(half width) at --time (UTC, mid-exposure of the new stack), with their predicted magnitude and separation from the candidate."""
import csv,json,argparse,urllib.request,urllib.parse,numpy as np
def sexa(v,hours):
    s='M' if v<0 else ''; v=abs(v)/(15 if hours else 1); return '%s%02d-%02d-%05.2f'%(s,int(v),int(v*60%60),v*3600%60)
def ident(ra,de,t,box):
    q={'mpc-code':'500','obs-time':t.replace('T','_')+(':00' if len(t)==16 else ''),'fov-ra-center':sexa(ra,True),'fov-dec-center':sexa(de,False),'fov-ra-hwidth':box,'fov-dec-hwidth':box}
    r=json.load(urllib.request.urlopen('https://ssd-api.jpl.nasa.gov/sb_ident.api?'+urllib.parse.urlencode(q),timeout=60)); return r.get('fields_first',[]),r.get('data_first_pass',[]) or []
def hms(s,hours):
    p=[float(x) for x in s.replace('+','').replace('-',' ').replace(':',' ').replace("'",' ').replace('"',' ').split()]; v=p[0]+p[1]/60+p[2]/3600; return v*(15 if hours else 1)*(-1 if s.strip().startswith('-') else 1)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('candidates'); ap.add_argument('--time',required=True); ap.add_argument('--top',type=int,default=5); ap.add_argument('--box',type=float,default=.1); o=ap.parse_args()
    C=[c for c in csv.DictReader(open(o.candidates)) if not c['flags']][:o.top]
    for c in C:
        ra,de=float(c['ra']),float(c['dec'])
        try: f,rows=ident(ra,de,o.time,o.box)
        except Exception as e: print('RA %.5f Dec %+.5f: no answer (%s)'%(ra,de,e)); continue
        print('candidate RA %.5f Dec %+.5f, S/N %s, G about %s: %d known bodies within %.2f deg'%(ra,de,c['snr'],c['mag'],len(rows),o.box))
        out=[]
        for r in rows:
            d=dict(zip(f,r)); a=hms(d.get('Astrometric RA (hh:mm:ss)','0 0 0'),True); b=hms(d.get('Astrometric Dec (dd mm\'ss")','0 0 0').replace("'",' ').replace('"',''),False)
            out.append((np.hypot((a-ra)*np.cos(np.radians(de)),b-de)*3600,d.get('Object name'),d.get('V magnitude') or d.get('Visual magnitude (V)')))
        for sep,n,v in sorted(out)[:3]: print('   %6.0f arcsec  %s  V %s'%(sep,n,v))
