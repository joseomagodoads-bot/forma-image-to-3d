# Validation notes

[Project overview](../README.md) · [Gallery](../README.md#brazil-10-character-study) · [Model](../README.md#brazil-10-character-study)

## What the comparison measures

We projected the final model through the calibrated camera and compared the result to the hand-traced outline of the [reference shown in the comparison](../gallery/reference-vs-model.jpg). The two masks overlap by **95.26%** using intersection over union. The trace simplifies fine strands and small gaps between curls.

| Overlap | Missing from the projection | Outside the reference |
| ---: | ---: | ---: |
| 95.26% | 11,970 pixels | 11,597 pixels |

The original outline overlay shows differences in blue and coral. The score applies to this one projection. It cannot measure facial likeness, the back of the character or physical depth. See the [raw measurement](../validation/silhouette.json) and [outline points](../reconstruction/ref/measures.json).

## File integrity

The [export inspection](../validation/model.json) checks the glTF header, buffers, normals, index bounds, UVs, colors and joint weights. The [scene comparison](../validation/scene-match.json) checks that mesh data, material values and decoded texture pixels agree between the GLB and the local rendering scene. The [rig audit](../validation/rig.json) checks the hierarchy, bind transforms, elbow motion, hand attachments and floor contacts.

The recorded test used Python 3.12.16, NumPy 2.3.5 and Pillow 13.0.0. The default build reproduced the 49,384,120-byte GLB exactly. Other environments may encode images or round floating-point values differently. The packaged model has SHA-256 digest `25c103e3427839b0018c022192f2f85aa282c6578bea2a4918be46e9a52ff0bd`.

The following commands apply to the complete bundle, not the source-only snapshot. Run them from its root.

```sh
python tools/verify.py
python reconstruction/code/inspect_glb.py models/brazil-10.glb
python reconstruction/audit/binary.py models/brazil-10.glb rig-check.json
```

## Limits

- The model uses Y up and +Z forward. Its chosen height of 1.825 m provides a working scale.
- The root joint places the hierarchy. Only its descendants directly influence vertices. The audit checks selected joint rotations. Extreme poses may produce collisions.
- Some UV coordinates extend beyond the unit square for texture repetition. The audit found no zero-area triangles or collapsed UV triangles.
- The reference supplied a single frontal view. Side profiles, heel position, hidden clothing and back hair are inferred. The face and fingers are stylized.
- The viewer plays rendered frames. Use the GLB itself for free camera movement and mesh editing.
