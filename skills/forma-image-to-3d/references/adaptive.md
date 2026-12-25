# Match construction to the source

## Establish evidence

Open the current input, note the subject, apparent lens and visible features. A comparison screenshot can include a source panel, a failed model and phone controls. Recover the original input if possible. Otherwise isolate the reference panel and disclose lost resolution.

Define a test before coding. For a cup, inspect the cavity from above and handle thickness from the side. For a bicycle, check gaps between the frame and wheels. For an open skirt, check the continuity of the visible leg and its placement inside the fabric. For an apple, check the stem, sides and top.

The host interprets the scene, chooses a method and separates components. Changing only the filename should preserve geometry. Changing image content or framing should change the corresponding mask and measurements.

## Isolated objects

Use a new output folder on each run. Run commands from the skill directory.

```bash
python scripts/reconstruct.py --subject-category object --image input.png --out trial --render
python scripts/reconstruct.py --subject-category object --image cup.png --form hollow --out open-vessel --render
python scripts/reconstruct.py --subject-category object --image bottle.jpg --form turned --out closed-vessel --render
python scripts/reconstruct.py --subject-category object --image front.png --mask mask.png --side profile.png --out side-guided --render
python scripts/audit_studio.py trial trial/check.json
```

| Method | Suitable subjects | Method and assumptions |
| --- | --- | --- |
| medial | Organic volumes, protrusions and openings | Lift inscribed discs into spheres and extract the field boundary with dual cells. Depth symmetry is an assumption. Brightness never controls relief. |
| turned | Closed objects with a vertical axis and circular sections | Estimate axis, diameter and tilt from the silhouette. Choose another approach for a box or an oblique axis. |
| hollow | Open cups and vases with a visible circular rim | Infer rim, wall thickness, inner surface and floor. Fuse side handles. Check the interior from above and at an angle. |

Inspect `mask.png` after alpha extraction or simple border-based background selection. For busy scenes trace the subject and openings with host vision and pass a same-size white-on-black image to `--mask`. Separate overlapping parts and regions at different depths. Revise truncated contours, leaked background, joined limbs and mirrored markings.

With `medial`, pass a second isolated view facing right to `--side`. Match vertical scales. This profile constrains depth by height but cannot separate overlapping branches. Without a profile use `--depth` when supported by evidence. Use `--samples 96` for drafts and 156 to 256 for refinement. More samples improve contour resolution only. Set `--roughness` and `--metallic` between zero and one. Start with vertex colors and one material. Use separate components when interior surfaces, gloss, pattern, transparency or joints require individual control.

## Assemblies and articulated figures

Choose roles based on observed parts. Adapt the object and creature plans with `--jobs`. Define interfaces, hidden surfaces and contact criteria. For a portrait measure contour, pupil angle, chin, joints, hands, feet and clothing curves.

1. Run `python scripts/forma.py init --image input.png --category portrait --project project`. Other categories include `object`, `creature` and `subject`.
2. Complete the contract. Use `reference.Calibrated(cx, floor, pitch, metres_per_pixel)` to transform landmarks from pixels with x right, y down and z toward the viewer to meters with Y up. Reverse face winding if the producer uses pixel-space mathematical orientation. Use `screen` for inverse projection. Check a hand and a contact point before assembly. Connect landmarks, depths and bone parents with `joints`.
3. Build a 3D armature. Record six projections and cross sections where fit remains uncertain. Expose sampling functions so fine geometry follows the supporting surface. Check pose and each subsequent layer.
4. Use opacity in (0,1]. For two-sided fabric compute transmission through both surfaces. GLB uses BLEND. The local rasterizer sorts contributions by depth, accumulates linear color and samples shadows. Other viewers may composite differently.
5. Write the [runtime manifest](runtime.md). Check measurements and parts before setting `reference_sha256`. The context supplies the image path, digest, contract and materials. Reject a changed input or incomplete contract. This check establishes provenance only.
6. Compare the aligned reference mask and rendered alpha with `reference.compare`. Blue indicates missing area and coral indicates extra area. Intersection over union measures only the silhouette. Recheck local details, profile and projection after edits. Reopen the GLB and compare to the serialized scene.

## Outputs and limits

The isolated route produces `model.glb`, `model.f3`, `mask.png` and `audit.json`. The render option adds views and a reprojected mask. The component route tracks modules and source version. Disclose sampled colors, inferred views, open edges, intersections and disconnected pieces. Inspect more than the front.

For generalization checks use at least two inputs of different categories or topology. Confirm that positions and indices change. Label synthetic cases. Test fresh inputs without branching on filenames. Evaluate bespoke artistic fidelity separately.

From outside this directory run `python PATH/tests/workflow.py PATH report.json` for project and binary checks and `python PATH/tests/unseen.py PATH/scripts --out control` for two synthetic shapes and their side projections. Keep synthetic outputs separate from user assets.
