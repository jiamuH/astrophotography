"""Template for the observing site. Copy to pipeline/site.py and fill in your own location (site.py is not tracked by git)."""
import astropy.units as u
from astropy.coordinates import EarthLocation
LAT,LON,HEIGHT=0.,0.,0.     # degrees north, degrees east, metres
def location(): return EarthLocation(lat=LAT*u.deg,lon=LON*u.deg,height=HEIGHT*u.m)
