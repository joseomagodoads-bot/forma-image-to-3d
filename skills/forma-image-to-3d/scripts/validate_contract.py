#!/usr/bin/env python3
"""Validate the FORMA geometry contract using the standard library."""
import argparse,json,math
from pathlib import Path


def validate(data):
    errors=[]
    coords=data.get('coordinates',{})
    if coords.get('up')!='+Y' or coords.get('front')!='+Z' or coords.get('units')!='meters':errors.append('Required coordinates are +Y up, +Z front, meters')
    if not isinstance(data.get('landmarks'),dict):errors.append('landmarks must be an object')
    else:
        for key,value in data['landmarks'].items():
            if not isinstance(value,list) or len(value)!=3 or not all(isinstance(x,(float,int)) and math.isfinite(x) for x in value):errors.append('Invalid landmark: '+key)
    bones=data.get('bones',[]);names=[x.get('name') for x in bones]
    if len(names)!=len(set(names)):errors.append('Duplicate bones')
    for b in bones:
        parent=b.get('parent')
        if parent is not None and parent not in names:errors.append('Missing parent bone: '+str(parent))
    for name in ('front','back','left','right','top','bottom'):
        view=data.get('views',{}).get(name)
        if not isinstance(view,dict):errors.append('Missing view: '+name);continue
        if view.get('source') not in ('observed','inferred','partially_observed'):errors.append('Invalid view source: '+name)
        if not isinstance(view.get('confidence'),(int,float)) or not 0<=view['confidence']<=1:errors.append('Invalid confidence: '+name)
    if data.get('ready') and not data.get('landmarks'):errors.append('Contract marked ready without landmarks')
    return {'valid':not errors,'errors':errors,'note':'Inferred views represent assumptions. They provide no new photographic evidence.'}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('contract');a=p.parse_args()
    result=validate(json.loads(Path(a.contract).read_text(encoding='utf8')))
    print(json.dumps(result,ensure_ascii=False,indent=2));raise SystemExit(0 if result['valid'] else 2)
