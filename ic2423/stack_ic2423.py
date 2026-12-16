"""Superseded by the pipeline: same as  python3 -m pipeline.stack "IC 2423"  (run from the astrophotography folder). Extra options are passed on."""
import os,sys; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
sys.argv[1:1]=['IC 2423']
from pipeline.stack import main; main()
