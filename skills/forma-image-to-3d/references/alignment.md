# Image registration and correction

This workflow is portable: use any host that can inspect images and write the
plan. The compiler and measurement run in the bundled local Python code. A
host without image access can consume annotations created in another chat.

1. Open the original image (not a comparison board). Fix orientation. Mark
   semantic boundaries, landmarks and genuine cutouts. Record what cannot be
   observed. Give exact mesh IDs to the components you ask the host to build.
2. Before tuning materials, build a coarse draft with those IDs. Use at least
   four distinctive visible points to register the camera and two on separate
   meshes reserved for evaluation. Spread landmarks over the object; prefer
   natural features like eye corners, hinges, buckles or seam endpoints.
   Avoid counting the same contour shape twice.
3. Build the following JSON. When using the automated project executor set
   `alignment_plan` in its manifest; optionally run with `--strict-alignment`.
   The file hash binds the review to that source (compute locally).

```json
{
  "reference_sha256": "<exact SHA-256>",
  "size": [1728, 1152],
  "camera_search": {"yaw": [-55, -5], "pitch": [5, 45], "roll": [-15, 15]},
  "landmarks": [
    {"id": "ring", "visibility": "visible", "role": "check",
     "pixel": [525, 778], "meshes": ["Forged carrying ring -1"],
     "fraction": [0.5, 0.5, 0.5], "tolerance_px": 26, "confidence": 0.89},
    {"id": "rear_hinge", "visibility": "inferred"}
  ]
}
```

The example is one landmark, not a complete plan. The optional fraction expresses
a reproducible point in the union of the named mesh bounds, in XYZ. Use the center
for reliable small features; do not treat bounds of a complex mesh as a tracked
surface landmark. Define your tolerances before examining results.

```sh
python scripts/align_reference.py --image original.jpg --glb model.glb \
  --plan alignment.json --out evidence/alignment --strict
```

4. Review the PNG: white dots are observations; green or red dots show projected
   positions. The JSON contains the signed displacement and the offending
   components. Re-check an angle at the search edge before editing geometry.
   The camera fit is orthographic. Perspective photos can require a different
   supported camera model; do not stretch the body to compensate for the lens.
5. Have the current vision host inspect the overlay and advise local edits.
   Correct the implicated layers, inspect interference in neutral side views,
   and rebuild. Use the same reference and preserve a frozen camera for before/
   after renders. If a held-out point is used to drive a correction it is now
   a tuning point, not an independent test; add another observation for review.
   Do not call the model identical from a passing report: this tests specific
   measured positions, not full silhouette, surface, lighting or the hidden
   side. Use a real second view to validate depth when possible.
