"""Shared calibration for the 1008 × 1792 reference. Estimated foreshortening."""
import numpy as np
from pathlib import Path
import json
READING=json.loads((Path(__file__).parent.parent/'ref'/'reading.json').read_text())
K={k:v[:2] for k,v in READING['anchors'].items()}
cfg=READING['camera']
PITCH=cfg['pitch']
C=np.cos(np.radians(PITCH))
S=cfg['scale']
from reference import Calibrated
calibration=Calibrated(cfg['cx'],cfg['floor'],PITCH,S)
world=calibration.world
def camera(px,py):
    return world([px,py,0]).tolist()
def rot(deg):
    a=np.radians(deg);return np.cos(a),np.sin(a)
def head(xyz):
    l,r=np.array(K['eye_L']),np.array(K['eye_R'])
    mag=np.linalg.norm(r-l)/104
    t=np.degrees(np.arctan2(l[1]-r[1],r[0]-l[0]))
    c,s=rot(t-.5);rz=np.array([[c,-s,0],[s,c,0],[0,0,1]])
    c,s=rot(-5);ry=np.array([[c,0,s],[0,1,0],[-s,0,c]])
    c,s=rot(1.);rx=np.array([[1,0,0],[0,c,-s],[0,s,c]])
    rel=(np.asarray(xyz)-[0,1.645,.103])*[mag*1020,755,810]
    rel[...,1]+=10*np.clip(rel[...,1]/85,0,1)**1.7
    rel[...,0]*=1-.07*np.clip(-rel[...,1]/47,0,1)
    return rel@(rz@ry@rx).T*[1,-1,1]+[*((l+r)*.5),114]
