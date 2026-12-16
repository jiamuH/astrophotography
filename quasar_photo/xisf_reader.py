"""Minimal reader for uncompressed monolithic PixInsight XISF images (now in pipeline/core.py)."""
import os as _os,sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..'))   # the astrophotography folder, for the pipeline package
from pipeline.core import read_xisf
