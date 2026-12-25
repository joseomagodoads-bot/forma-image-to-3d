"""Studio materials for the Brazil kit, bronze skin and warm brown hair."""
from pigment import SWATCH
def material_table(modules):
    def m(c,r=.55,metal=0,k=0):
        return dict(color=c,roughness=r,metallic=metal,kind=k,double_sided=True)
    mats=dict(skin=m(SWATCH['skin'],.63,0,1),lip=m(SWATCH['lip'],.47,0,1),
              sclera=m('#ffefeb',.48,0,5),iris=m('#ffffff',.50,0,5),paint=m('#ffffff',.55,0,5),
              lash=m('#190d09',.8),brow=m('#391e12',.82),velvet=m('#1e172c',.79),
              lace=m('#21172b',.67),silver=m('#e9e0ef',.25,.87,4),
              gold=m('#db942f',.31,.78,4),gem=m(SWATCH['gem'],.24,.08,0),
              pearl=m('#fff3e8',.27,.14),sole=m('#fff6e9',.66),
              polish=m(SWATCH['polish'],.28,0,0))
    for key in ('hair_dark','hair','hair_mid','hair_light'):mats[key]=m(SWATCH[key],.51,0,2)
    for key in ('dress','dress_light','yellow','green','navy','white'):mats[key]=m(SWATCH[key],.45,0,3)
    for mod in modules:
        for k,v in getattr(mod,'MATS',{}).items():
            mats[k]=m(*v) if isinstance(v,(tuple,list)) else dict(double_sided=True,**v)
    return mats
