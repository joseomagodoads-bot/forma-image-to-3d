"""Capture coordinates, verify image identity and compare projected outlines."""
from pathlib import Path
import hashlib,json
import numpy as np
from PIL import Image,ImageDraw

def verified(project,config):
    """Only bind a component manifest to the evidence that informed it."""
    project=Path(project).resolve()
    meta=json.loads((project/'forma_project.json').read_text(encoding='utf8'))
    path=(project/meta['source']['path']).resolve()
    if not path.is_relative_to(project):raise ValueError('Image outside project directory')
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    contract=json.loads((project/'contracts'/'scene.json').read_text(encoding='utf8'))
    if digest!=meta['source']['sha256'] or digest!=contract['reference_sha256']:
        raise ValueError('The image changed. Update the contract and all dependent parts.')
    if config.get('reference_sha256')!=digest:
        raise ValueError('Review the geometry and set reference_sha256 to the current image digest.')
    from validate_contract import validate
    check=validate(contract)
    if not check['valid']:raise ValueError(check['errors'])
    if not contract.get('ready') or not contract.get('landmarks'):
        raise ValueError('Missing spatial landmarks or unreviewed contract.')
    return {'source':str(path),'reference_sha256':digest,'scene':contract}

class Calibrated:
    """Orthographic lifting with explicit inferred z. Image origin is top left."""
    def __init__(self,cx,floor,pitch,metres_per_pixel):
        self.pitch=float(pitch)
        self.scale=float(metres_per_pixel)
        if not (self.scale>0 and abs(self.pitch)<85):raise ValueError('Invalid calibration')
        self.cx=float(cx);self.floor=float(floor)
        self.cs=np.cos(np.radians(pitch));self.sn=np.sin(np.radians(pitch))
    def world(self,xyz):
        x,y,z=np.moveaxis(np.asarray(xyz,dtype=float),-1,0)
        return self.scale*np.stack([x-self.cx,(self.floor-y+self.sn*z)/self.cs,z],axis=-1)
    def screen(self,xyz):
        x,y,z=np.moveaxis(np.asarray(xyz,dtype=float)/self.scale,-1,0)
        return np.stack([x+self.cx,self.floor-y*self.cs+z*self.sn,z],axis=-1)
    def camera(self,width,height):
        return (width,height,0,self.pitch,*self.world([width/2,height/2,0]),height*self.scale)
    def joints(self,xy,depths,parents):
        return [{'name':k,'parent':parents[k],'position':self.world([*xy[k],depths[k]]).tolist()} for k in parents]

def compare(mask,projected,target=None):
    """Blue missing pixels, coral extras. Compare only aligned images."""
    a=np.asarray(mask.convert('L'))>=128
    b=np.asarray(projected.convert('L'))>=128
    if a.shape!=b.shape or not a.any() or not b.any():raise ValueError('The masks are empty or have different sizes')
    if target:
        rgb=np.zeros(a.shape+(3,),dtype='uint8')
        rgb[:]=[31,29,38];rgb[a&b]=[213,202,223];rgb[a&~b]=[86,164,232];rgb[~a&b]=[248,110,81]
        Image.fromarray(rgb).save(target)
    return dict(intersection_over_union=float((a&b).sum()/(a|b).sum()),
        missing_px=int((a&~b).sum()),extra_px=int((b&~a).sum()),
        notice='This score compares projected outlines only. It excludes identity, materials and depth.')

def outline(shape):
    mask=Image.new('L',(shape['width'],shape['height']))
    ImageDraw.Draw(mask).polygon([tuple(q) for q in shape['outline']],fill=255)
    return mask
