"""Fill simbad_positions.json for names the Harvard mirror did not answer, using the CDS Sesame resolver (SIMBAD, then NED, then VizieR)."""
import json,re,subprocess
from urllib.parse import quote
C=json.load(open('simbad_positions.json'))
for n in ['IC 421','NGC 1999','HH 1','HH 2','IC 430','MCG-01-15-002','HH 1122','iot Ori','HD 36960','ups Ori','HD 37481','BF Ori','TYC 5333-24-1']:
    if n in C: continue
    o=subprocess.run(['curl','-sL','-m','7','https://cds.unistra.fr/cgi-bin/nph-sesame/-oI/SNV?'+quote(n)],capture_output=True,text=True).stdout
    s=re.search(r'%J\s+([\d.]+)\s+([+-][\d.]+)',o); print(n,s and s.groups(),'saved earlier: %s'%C[n] if n in C else '')
    if s and n not in C: C[n]=[float(s[1]),float(s[2])]
json.dump(C,open('simbad_positions.json','w')); print(len(C),'positions')
