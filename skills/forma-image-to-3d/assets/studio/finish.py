"""Blend measured swatches with a porcelain/satin collectible palette."""
from pigment import SWATCH
def material_table(modules):
    def m(c,r=.55,metal=0,k=0):
        return dict(color=c,roughness=r,metallic=metal,kind=k,double_sided=True)
    mats=dict(skin=m('#ffe4da',.68,0,1),lip=m(SWATCH['lip'],.47,0,1),
              sclera=m('#ffefeb',.48,0,5),iris=m('#ffffff',.50,0,5),paint=m('#ffffff',.55,0,5),
              lash=m('#1c101e',.8),brow=m('#382337',.82),velvet=m('#1e172c',.79),
              lace=m('#21172b',.67),silver=m('#e9e0ef',.25,.87,4),
              gold=m('#cc9b5d',.31,.78,4),gem=m(SWATCH['gem'],.18,.16,4),
              pearl=m('#f3e4ec',.27,.14),sole=m('#241924',.66))
    for key in ('hair_dark','hair','hair_mid','hair_light'):mats[key]=m(SWATCH[key],.51,0,2)
    for key in ('dress','dress_light'):mats[key]=m(SWATCH[key],.45,0,3)
    for mod in modules:
        for k,v in getattr(mod,'MATS',{}).items():
            mats[k]=m(*v) if isinstance(v,(tuple,list)) else dict(double_sided=True,**v)
    return mats
