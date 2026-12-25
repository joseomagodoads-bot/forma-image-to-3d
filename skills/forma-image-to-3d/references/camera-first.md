# Camera-first review for rigid subjects

Do not grade fidelity by aligning decorative points with an orthographic camera
when the source shows perspective. First separate the rigid surfaces that tell
you the camera from flexible, curved or moving pieces. For a chest, mark straight
front seams, visible side rails and corner posts on the lower case. Do not train
the camera on a hinged lid, tongue or teeth. Record whether the illustration
actually supports a single camera. If the object has no reliable straight edges,
this test is not applicable; obtain a second view or use a different documented
calibration method. Do not invent lines on organic surfaces.

The portable JSON ties to the original image SHA-256 and dimensions. Under
`rigid_axes`, include `width`, `height` and `depth`. Each item contains a unique
`id`, an `on` description, `phase` of `fit` or `check`, and two `segment_px`
endpoints. Use at least two independently placed fit edges and one held-out
edge per axis. Avoid tapered ornamental trim when measuring a rigid axis.

Add `regions` with each unique `id`, `box_px` as two image corners, `keep` as
the visual requirement, and `role` plus `construction`:

- `shape`: `mesh` or `cavity`. Compare geometry and real openings in clay.
- `material`: `pbr_layers`. Write separate `albedo`, `roughness`, and `relief`
  observations: where color changes, where light varies, and where there is
  actual relief. Do not imitate baked lighting by painting it into the model.
- `surface_mark`: `uv` or `decal`. Compare actual symbol size, outline,
  location and orientation on the final surface. The mark itself cannot
  authorize a hole. True slots or locks are shape requirements of their own.

Use `absent_roles` with a reason for a category genuinely not visible; never
omit observed material or decorative details just to make the plan pass.

```sh
python scripts/camera_gate.py --image source.png --plan camera-plan.json \
  --out evidence/camera --strict
```

Pass `--candidate alignment.json` to test a previous orthographic orientation
against the observed image axes. The tool preserves the comparison separately
from its pinhole evidence. PNG shows the lines; independent source crops are in
`studies/`. JSON records edge residuals and reasons. Run the project with
`camera_evidence_plan` plus `--camera-evidence-only` for a true pre-build check.
A blocked camera with that manifest stops the build before component execution.

Passing the camera evidence is **not** a matched camera render. The test checks
a pinhole hypothesis with a centered principal point; it does not recover the
camera translation, all lens properties, or hidden depth. The local studio now renders a pinhole view with `Stage.view(...,
perspective=(focal_px, distance))`; the renderer rejects geometry too close
to the camera and preserves perspective interpolation for UV and depth.
In a build manifest, set `perspective_view` with `focal_px` at source image
size, `distance`, view `center`, `yaw`, `pitch` and `roll`. The executor first
checks that candidate orientation against the reference axes, and only then
can write perspective draft and clay views. This is not an automatic solve
of the camera's absolute position; compare the draft and clay silhouette
before revising geometry. Then compare material and mark crops at fixed
lighting and scale. Annotating the three roles is not a finish pass.
