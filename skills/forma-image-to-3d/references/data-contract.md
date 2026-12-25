# Scene and component contract

Use meters, Y up, +Z front and a Y=0 ground plane. Set one shared origin before modeling. Keep measured and inferred landmarks in this space. Independent normalization would misalign the head, hair and jewelry.

## Scene

The project stores this structure in `contracts/scene.json`. Replace the digest and example data before setting `ready`.

```json
{
  "schema_version": 3,
  "coordinates": {"up": "+Y", "front": "+Z", "units": "meters", "ground": "Y=0"},
  "reference_sha256": "digest of the source bytes",
  "landmarks": {"chin": [0, 1.45, 0.08], "head_top": [0, 1.80, 0]},
  "bones": [{"name": "root", "parent": null, "position": [0, 0, 0]}],
  "views": {
    "front": {"source": "partially_observed", "confidence": 0.7, "notes": "Three-quarter source", "silhouette": []},
    "back": {"source": "inferred", "confidence": 0.2, "notes": "Proposed rear design", "silhouette": []},
    "left": {"source": "inferred", "confidence": 0.3, "notes": "Estimated", "silhouette": []},
    "right": {"source": "inferred", "confidence": 0.3, "notes": "Estimated", "silhouette": []},
    "top": {"source": "inferred", "confidence": 0.2, "notes": "Estimated", "silhouette": []},
    "bottom": {"source": "inferred", "confidence": 0.2, "notes": "Estimated", "silhouette": []}
  },
  "inferences": ["Estimated rear hair outline"],
  "component_interface": "build(context) -> list[mesh_record]",
  "ready": true
}
```

Supply all six views. Confidence is a judgment rather than a calibrated probability. Reserve `observed` for what the source actually shows. Orthographic projections from a perspective portrait usually include inference.

## Mesh records

Use finite NumPy arrays or Python lists. Each producer returns one or more records of this form.

```python
{
    "name": "eyelid_left",
    "layer": "eyes",
    "vertices": [[x, y, z]],
    "faces": [[a, b, c]],
    "normals": [[nx, ny, nz]],
    "uv": [[u, v]],
    "material": "skin",
    "joints": [[j0, j1, j2, j3]],
    "weights": [[w0, w1, w2, w3]],
    "source": "partially_observed",
}
```

Document any alternate interface and agree on identical names and semantics. Require valid indices, unit normals, per-vertex UVs and weights summing to approximately one. Duplicate seam vertices when needed. A rigid part can use one weight. Test blended weights around articulated garments.

## Code conventions

- Assign one file per producer. Only the coordinator edits shared contracts.
- Seed noise and strand placement for deterministic builds.
- Use the standard library, NumPy and Pillow. Avoid network access, package installation and external mesh or render tools in modules.
- Sample curves into geometry and write indexed triangles directly.
- Serialize GLB using JSON, aligned buffers, accessors and buffer views. Reopen it locally to check sizes, bounds and cross-references.
- Judge likeness and animation quality separately from structural validation.
