---
name: forma-image-to-3d
description: Reconstruct the subject of an image as a volumetric 3D model using local code and specialized host agents. Use for characters, creatures, objects, GLB assets, and visual refinements. Build geometry, UVs, materials, rigging and inspection renders locally without external 3D software, reconstruction APIs or image relief.
---

# FORMA 5.1 • Image-guided reconstruction

## Read the source before modeling

Follow the [visual reading guide](references/reading.md). Identify the original image among comparison screenshots. Have the host model record landmarks, camera, hierarchy, assumptions and tests as JSON. Run `scripts/preflight.py`, check projected regions and assign each one a producer. Keep lettering, embroidery and eyes inside the silhouette. Route figures to component modeling to preserve depth and prevent holes in clothing.

Use `scripts/compile_reading.py` for profiles defined in JSON and simple isolated shapes. Detailed articulated subjects require dedicated modules. Supply a validated context via `visual_plan` in the manifest, or use `preflight.prepare` and `check_modules` in the project runner. Show an intermediate preview during a long build and identify unfinished regions.

## Compound-subject fidelity gate

Declare the subject category when using the isolated-volume CLI. Do not use its single volume as the finished result for a person, creature or other compound subject. If needed, an explicit `--draft-only` run is useful to diagnose a silhouette, not to validate the garment, face or rear. Use the visual plan and separate authored geometry instead. A black number or smile is surface detail, not a hole. Preserve true open spaces rather than filling all enclosed pixels.

Compare with the source at a fixed camera and scale. Include a close-up of important landmarks, a neutral clay view and an independently rendered side/rear view of the same exported geometry. Label unseen surfaces as inferred. Do not use outline overlap as the only acceptance check.

## Rigid references: qualify the camera before regeneration

For a rigid object with visible planes, run [camera-first review](references/camera-first.md)
before fitting cosmetic landmarks. A front render cannot pass as a 3/4 reference
when the rigid projected axes disagree. Stop on camera evidence failure; do not
rebuild or polish the draft to compensate. Keep shape/cavity, materials (color,
roughness, relief), and symbols (UV/decal) as independent comparisons. A passing pinhole evidence check alone does not certify the draft: render with
an explicitly documented perspective camera, not the orthographic default.

## Register the image and close the correction loop

For fidelity work, use [registration and correction](references/alignment.md). The host records visible image landmarks before building, including holdouts, mesh-group ownership and uncertainty. Export a coarse draft and run `scripts/align_reference.py` against the actual GLB. A large residual or a camera at the search edge is a stop signal: verify correspondences and geometry before texture work. Keep the first camera and corrections reproducible. Run the same check on a revised draft, inspecting the annotated overlay and both the shaded and clay renders. Do not use inferred coordinates as measured reference pixels. Cross-host handoffs exchange the same JSON, not provider-specific calls.

## Select the construction method

Read [adaptive reconstruction](references/adaptive.md). Start from the current input and define a visible failure condition. If a screenshot shows a previous defect, retrieve the original reference and use the screenshot to diagnose the discrepancy. The host interprets the scene and chooses a method. The local scripts perform the calculations.

- For isolated objects use `python scripts/reconstruct.py --subject-category object --image input.png --out trial --render`. The default infers organic volume from inscribed spheres. Choose `--form turned` for a closed body of revolution or `--form hollow` for an open vessel with walls and a floor. Check the top and openings.
- For assemblies, characters, animals and scenes, separate regions, calibrate views and program the surfaces and their connections. Use `scripts/reference.py` for coordinate conversions and silhouette checks. Follow the [runtime guide](references/runtime.md). Build in stages until the subject-specific structure is present.
- Use `scripts/studio_build.py` only to reproduce the historical V4 example. A different input requires new measurements and construction. Verify source identity before applying finishes.

## Local execution

Use the Python standard library, NumPy for arrays and Pillow for image I/O. Compile the included rasterizer with a C++17 compiler. Program vertices, triangles, normals, UVs, skin weights, GLB serialization and inspection renders directly. Avoid Blender, bpy, Maya, external render engines, third-party 3D generators and reconstruction APIs. Use the host's vision capability to interpret the source.

Build one subject per image with complete front, side and rear surfaces. Record decisions for unseen parts. Preserve the visual identity of a drawing and explain the selected interpretation.

## Assign real work

Use the host's subagent tool when available. Give each worker an exclusive component and verifiable output. The planner `scripts/forma.py` tracks jobs and records evidence. It never launches AI models.

For detailed characters start with the [30-job studio plan](references/studio-jobs.json) and [studio guide](references/studio.md). Adapt roles, interfaces and dependencies to the subject. If the user requests 30 distinct workers and the host permits this, dispatch them in waves in addition to the coordinator. Separate analysis, modeling, finishing, technical audit and visual review. A custom plan supports up to 64 jobs. Split difficult areas into verifiable tasks and replace human anatomy with the actual parts of products, creatures and other subjects.

Reserve a worker slot for the coordinator. With four slots, run at most three other workers at once. Ask each producer to correct their own outputs. Report actual agents, tasks and components separately. If delegation is unavailable, set `agent_mode` to `sequential_host` and explain the limit. Never invent workers or call another service to work around host limits.

## Establish a shared scene

1. Open the original. Identify contours, expression, pose, materials and occlusion. Check earlier versions if available.
2. Create a fresh project with its reference and source digest. Choose category `portrait`, `object`, `creature` or the default `subject`. Supply `--jobs` for a custom plan.

   ```bash
   python scripts/forma.py init --category portrait --image reference.png --project project
   python scripts/forma.py plan --project project
   ```

3. Complete `contracts/scene.json` using the [scene contract](references/data-contract.md). Share the origin, scale, meters, Y up, +Z front, landmarks, bones, component boundaries, planned views and confidence.
4. Send the briefs in `handoffs/` to actual workers. Each producer reads the reference and dependency interfaces before writing their file.

Project a 3D mannequin from the front, back, sides, top and bottom before adding finishes. Compare the source view, correct landmarks in a single coordinate system and update the same structure on each pass. Share the first preview for lengthy jobs.

Prioritize silhouette, face proportions, eyes, hairline and garment drape before pores, strands and gems. If a full figure is requested from a cropped reference, complete missing regions coherently and mark them as inferred. Include a bust only as an extra inspection view.

## Build and integrate

Require executable component code with stable identifiers. Use `build(context)` or a documented equivalent that returns meshes, sampled curves, material assignments and rig bindings. Keep components at the shared scale. Load only an explicit list of reviewed modules.

Implement subdivision and interpolation locally. Choose sections, implicit fields, parametric surfaces and landmark-controlled meshes as needed. Give cavities and walls real depth. Keep skin, eyes, strands, textiles and jewelry independently editable. Refine generic primitives into subject-specific geometry.

Generate UVs and procedural maps locally. Document any authorized albedo sample from the reference. Model the eyes, nose and mouth directly. Produce a neutral-material view of the geometry.

Follow [execution evidence](references/execution-evidence.md). For each delegated job record the real agent, assignment, code, digests, dependencies and evidence. Reserve `reviewed` for completed independent review.

```bash
python scripts/forma.py receipt --project project --data receipt.json
python scripts/forma.py status --project project
python scripts/forma.py validate --project project
python scripts/validate_contract.py project/contracts/scene.json
```

Run the reviewed component manifest with `scripts/generate_project.py`. The planner and receipt commands only track work. To rebuild the advanced example, use `python scripts/studio_build.py --out result --orthos --layers --frames 72`. See [runtime](references/runtime.md) for dependencies, per-object plans and demo commands.

## Render, compare and correct

Use the local rasterizer with depth testing, smooth normals and interpolated UVs. Explain approximations in reflection, transmission or skin shading.

From the exported geometry render a reference-camera comparison, full subject where appropriate, six views, a neutral material and close-ups. Additional viewpoints show the model's assumptions about the rear. Only genuine source images provide independent evidence.

Check color, normals, indices and transparency against the GLB with `scripts/audit_studio.py`. Camera mode 3 provides foreground color and mode 2 provides alpha.

Send the reference and actual renders to an independent reviewer. Follow the [visual acceptance criteria](references/visual-acceptance.md). Correct identity, silhouette, fit, hair, clothing, jewelry and material issues and render again. Stop refining microdetails when they no longer address visible defects.

Distinguish `implemented`, `integrated` and `reviewed`. Technical validation establishes file structure, mesh counts and rig data. Make visual claims only after inspection. Label an incomplete iteration and list remaining defects.

## Delivery

Deliver the GLB, reproducible project code, report and a phone-friendly preview. Include a JPG or PNG and, when possible, a silent turntable rendered from the model. Label any static contact sheet accurately. Keep the installation separate from project outputs. Save project results at the requested destination, include dependencies, identify completed assignments and preserve previous versions.
