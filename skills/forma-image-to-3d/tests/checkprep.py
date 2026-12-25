"""Local profile test using a synthetic lamp. Run python checkprep.py SKILL_PATH"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

def fixture(image):
    im = Image.new("RGBA", (240, 280))
    pen = ImageDraw.Draw(im)
    pen.rectangle((114, 102, 126, 233), fill="#edb64c")
    pen.rounded_rectangle((68, 226, 172, 248), 9, fill="#133b46")
    pen.polygon([(88, 32), (152, 32), (208, 111), (32, 111)], fill="#cf4936")
    im.save(image)
    return im

def reading(image):
    def layer(name, parent, box, anchors, sample, rings, test):
        return dict(id=name, parent=parent, role="volume", box=box, anchors=anchors,
                    sample=sample, axis="y", profiles=[[[120,y,0,r,r] for y,r in rings]],
                    hidden="Assumed solid circular sections.", test=test)
    return dict(category="object",method="parts",size=[240,280],
                reference_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                camera=dict(cx=120,floor=248,pitch=0,scale=.001),
                anchors=dict(ground=[120,248,0],foot=[120,226,0],joint=[120,111,0],top=[120,32,0]),
                parts=[layer("base",None,[68,226,172,248],["ground","foot"],[100,237],
                             [(226,43),(229,50),(236,52),(244,51),(248,43)],"104 mm base."),
                       layer("stem","base",[114,102,126,233],["foot","joint"],[120,161],
                             [(102,6),(233,6)],"12 mm stem joining base and shade."),
                       layer("shade","stem",[32,32,208,111],["joint","top"],[119,73],
                             [(32,32),(111,88)],"Shade with 176 mm lower diameter.")])

def trial(d):
    from preflight import prepare
    from compile_reading import compile_plan
    from inspect_glb import load
    from reference import compare, Calibrated
    image=d/"lamp.png"
    original=fixture(image)
    plan_path=d/"plan.json"
    plan_path.write_text(json.dumps(reading(image),ensure_ascii=False),encoding="utf8")
    plan=json.loads(plan_path.read_text(encoding="utf8"))
    compiled=prepare(image,plan,d/"preflight")
    colors=[p["measured_rgb"] for p in compiled["layers"].values()]
    assert colors==["#133b46","#edb64c","#cf4936"]
    invalid={}
    for case,patch,reason in [("route",dict(method="turned"),"parts method"),
                              ("source",dict(reference_sha256="0"*64),"mismatch")]:
        try:
            compile_plan(image,dict(plan,**patch),d/case)
        except ValueError as e:
            assert reason in str(e) and not (d/case/"model.glb").exists()
            invalid[case]=str(e)
        else:
            raise AssertionError(case)
    out=d/"model"
    result=compile_plan(image,plan,out)
    exact=json.loads((out/"exact.json").read_text())
    assert exact["ok"] and result["valid"] and result["meshes"]==result["materials"]==3
    doc,_,get=load(out/"model.glb")
    camera=Calibrated(120,248,0,.001)
    mask=Image.new("L",original.size)
    draw=ImageDraw.Draw(mask)
    geometry={}
    for mesh,diameter in zip(doc["meshes"],[104,12,176]):
        part,=mesh["primitives"]
        v=get(part["attributes"]["POSITION"]).astype(float)
        f=get(part["indices"]).reshape(-1,3)
        edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
        assert np.all(np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)[1]==2)
        a,b,c=v[f].transpose(1,0,2)
        volume=float((a*np.cross(b,c)).sum()/6)
        assert volume>0
        dims=np.ptp(v,axis=0)*1000
        np.testing.assert_allclose(dims[[0,2]],diameter,atol=1)
        geometry[mesh["name"]]=dict(dims_mm=dims.round(2).tolist(),volume_cm3=round(volume*1e6,3))
        xy=np.rint(camera.screen(v)[:,:2]).astype(int)
        for triangle in xy[f]:
            draw.polygon(triangle.ravel().tolist(),fill=255)
    score=compare(original.getchannel("A"),mask)
    assert score["intersection_over_union"]>.97
    return dict(synthetic=True,subject="Schematic table lamp",plan=plan,colors=colors,
                rejected=invalid,glb=result,exact=exact,geometry=geometry,front=score)

if __name__=="__main__":
    sys.dont_write_bytecode=True
    if len(sys.argv)>1:
        root=Path(sys.argv[1])
        sys.path.insert(0,str(root if root.name=="scripts" else root/"scripts"))
    with tempfile.TemporaryDirectory() as tmp:
        report=trial(Path(tmp))
    (Path(sys.argv[2]) if len(sys.argv)>2 else Path.cwd() / "checkprep.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
