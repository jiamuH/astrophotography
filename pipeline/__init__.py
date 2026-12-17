"""Calibration and stacking of the ZWO ASI2600MC Duo frames on the ASIAIR drive.
Modules: core (shared image functions), calibration (index of master frames, making masters, choosing them for a frame),
stack (align and combine one target over any number of nights). Run from the astrophotography folder, e.g. python3 -m pipeline.stack "M 96"."""
import os
DATA='/Volumes/Jiamu12/asiair_data/'
OTHER_DATA=['/Volumes/Jiamu11/ASIAIR_data/','/Volumes/Jiamu10/ASI2600MC/']      # also searched by name when the drive is connected
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the astrophotography folder
