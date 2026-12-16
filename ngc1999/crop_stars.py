"""Enlarged pixels of a few stars from the finished picture. Usage: python3 crop_stars.py output.png"""
import sys; from PIL import Image; Image.MAX_IMAGE_PIXELS=None
i=Image.open('plots/ngc1999_full.png'); o=Image.new('RGB',(1840,460)); 
for n,(x,y) in enumerate(((2520,2190),(4907,1602),(5224,2135),(4227,2329))): o.paste(i.crop((x-28,y-28,x+28,y+28)).resize((455,455),0),(n*460,0))
o.save(sys.argv[1])
