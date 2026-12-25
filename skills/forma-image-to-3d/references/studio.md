# FORMA Studio 4

## From reference to components

The host interprets the source. Local code constructs the programmed geometry. Running the example unchanged reproduces the same figure, so use new measurements for each new reference.

1. Mark centers, contours, pose tangents and occlusions in pixels. Use pupil spacing as a portrait scale or the largest visible dimension for rigid objects. Separate identity, gesture and finish references.
2. Choose a vertical axis and common volume hypothesis. Build an articulated mannequin with volumes, supports and axes. Project six views in code, refine the source and profile fits and document inferred surfaces in `contracts/scene.json`. Complete missing areas with consistent proportions and style.
3. Adapt [studio-jobs.json](studio-jobs.json). If requested and supported, assign a separate worker to each job. With three slots, dispatch ready jobs as slots open. Give each producer the source, contract and required dependency interfaces. Send reviewers the source and output without suggesting a verdict.
4. Apply pose transforms once to the assembly. Use eyelids as fitting surfaces for irises and lashes, the torso for clothes and chains, and arms for lace. Use 1 to 3 mm offsets where layers need separation.
5. Inspect neutral, dressed and finished stages. Check the axes against all six projections. Examine silhouette continuity, joints, support and gaps at three-quarter angles. Correct defects before rendering the turntable. Label inferred areas.
6. Export the same positions, indices, normals, colors, UVs and materials used by the rasterizer. Reopen the GLB and document remaining differences and untested cases. Renderer lighting stays outside the GLB.

## New projects

Run from the skill directory. Use a separate project folder for each source. The portrait plan has 30 jobs by default. Object and creature plans differ. Supply `--jobs` for custom regions.

```bash
python scripts/forma.py init --category portrait --project project --image reference.jpg
python scripts/forma.py plan --project project
python scripts/forma.py validate --project project
```

The planner tracks dependencies, artifacts and reviews. Read [execution evidence](execution-evidence.md). Record actual host agent identities or disclose sequential work. Refresh digests after corrections. Separate overall visual review from per-file review.

## Rebuild the fixed example

Use Python 3.10+, NumPy and Pillow. Rendering also requires a C++17 compiler. OpenMP is optional. No pretrained model download is needed.

```bash
python scripts/studio_build.py --out export --model-only
python scripts/studio_build.py --out proof --preview
python scripts/studio_build.py --out complete --orthos --layers --frames 72
python scripts/audit_studio.py complete complete/check.json
```

In `assets/studio`, `skeleton.bind` defines metric joints and `figure.MODULES` lists producers. Producers expose `build(ctx)` and can declare `MATS`. The loom module handles sweeps, grids, interpolation and grouping. The figure module applies head rotation and transitions to long hair. Finish, patina and weave modules handle materials and textures.

The figure is preposed. Test rig deformation before animation. Clothing and hair can intersect under large movements. Printing requires a separate union and topology review.

For another character, copy only needed modules to a work directory and adapt surfaces, skeleton, materials, camera and pose guides. Point `LIB` in a copy of the studio builder at the new directory, review the module list and preserve the original.

Inspect `geometry.json` for hashes and geometry checks. The renderer loads `model.f3` and the GLB embeds the maps. The orthographic views include alpha. The layers option adds six mannequin guides and four stages. Each GIF angle is a fresh projection of the mesh under approximate studio lighting. Other viewers may show different shading.

The independent audit checks the scene against the binary, including index buffers, colors, normals, UVs, material assignments and bind transforms. Review map names and counts for each new project. Test visual identity and movement separately.
