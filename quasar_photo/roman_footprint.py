"""Sky footprint of the 18 Roman Wide Field Instrument detectors, from the official aperture file."""
import xml.etree.ElementTree as ET
import numpy as np
import astropy.units as u

def _ideal_to_telescope(a, x, y):
    t=np.radians(float(a['V3IdlYAngle'])); p=float(a['VIdlParity'])
    return float(a['V2Ref'])+p*x*np.cos(t)+y*np.sin(t), float(a['V3Ref'])-p*x*np.sin(t)+y*np.cos(t)

def detector_corners(center, position_angle, path='roman_siaf.xml'):
    """Corners of each detector on the sky. The instrument centre (WFI_CEN) is put at `center`, and
    position_angle [degrees, east of north] is the direction of the instrument's +Y axis."""
    ap={}
    for e in ET.parse(path).getroot().iter('SiafEntry'):
        d={c.tag:c.text for c in e}; ap[d['AperName']]=d
    c=ap['WFI_CEN']; t=np.radians(float(c['V3IdlYAngle'])); p=float(c['VIdlParity']); out={}
    for n in ['WFI%02d_FULL'%i for i in range(1,19)]:
        a=ap[n]; x,y=[np.array([float(a['%sIdlVert%d'%(q,i)]) for i in range(1,5)]) for q in 'XY']
        v2,v3=_ideal_to_telescope(a,x,y); v2=v2-float(c['V2Ref']); v3=v3-float(c['V3Ref'])
        X=p*(v2*np.cos(t)-v3*np.sin(t)); Y=v2*np.sin(t)+v3*np.cos(t)   # inverse rotation about WFI_CEN
        ang=position_angle+np.degrees(np.arctan2(p*X,Y))               # east offset is p*X when +Y is north
        out[n[:5]]=center.directional_offset_by(ang*u.deg,np.hypot(X,Y)*u.arcsec)
    return out
