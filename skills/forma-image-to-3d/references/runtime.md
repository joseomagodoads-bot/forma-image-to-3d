# Local runtime

## Dependencies

Use Python 3.10+, NumPy and Pillow. No neural weights or external 3D engine are downloaded. Rendering requires a C++17 compiler. The bundled rasterizer supports `g++ -O3 -fopenmp` and serial compilation without OpenMP. If a host cannot run code, deliver source and contracts and identify unexecuted steps. If delegation is unavailable, declare sequential execution.

For isolated input see [adaptive reconstruction](adaptive.md) and `scripts/reconstruct.py`. For assemblies and articulated subjects write components and a manifest. The runtime does not call an AI service.

## Component manifest

The coordinator writes `contracts/runtime.json` after measuring the current input. Replace the example component and digest with the project's values.

```json
{
  "reference_sha256": "source digest from forma_project.json",
  "components": [{"id":"body", "path":"components/body.py"}],
  "materials": {"metal":{"color":"#747784","roughness":0.35,"metallic":0.9}},
  "bones": [{"name":"root","parent":null,"position":[0,0,0]}],
  "context": {},
  "filename": "model.glb",
  "camera": {"width":900,"height":1200,"yaw":15,"pitch":0,"center_y":1.0,"extent":2.2,"supersample":2}
}
```

Check the input hash and mark the scene contract `ready` after landmark review. Each module returns geometry matching the [data contract](data-contract.md) and references declared materials and bones. Include helpers with `"build": false`. An explicit `postprocess` module may provide `apply(parts,bones,context)` for contact and weight corrections.

```bash
python scripts/generate_project.py --project project --render
python scripts/inspect_glb.py project/output/model.glb --report project/evidence/glb_check.json
```

Review each file before listing it. The import check identifies incompatible dependencies but provides no isolation for untrusted code.

Supply `--jobs jobs.json` to `forma.py init` to customize tasks. Each list item has `id`, `depends_on`, `task` and `owned_path`. Assign actual regions such as frames, shells, wheels, seams, glass or ornaments. The planner rejects missing dependencies and cycles. Portrait mode loads 30 tasks by default and `--legacy` selects the 16-task plan. See [studio](studio.md).

## Earlier portrait example

The modules in `assets/portrait/modules/` reconstruct a specific dark-haired figure with violet eyes, a black dress and jewelry. The lower body is inferred. Use this example only to reproduce that study.

```bash
python scripts/build_portrait.py --output result --render
python scripts/render_views.py --scene result/scene.f3 --output result --frames 30
```

This produces a GLB with embedded PNG maps, a report and previews. Materials come from `procedural_materials.py`, weights from `pose_rig.py`, export from `code_mesh.py` and readback from `inspect_glb.py`. The UV cleanup splits seams and repairs degenerate parameterizations while preserving attributes. Its small repeated charts are a starting point for authored atlases. The scene writer supplies the same positions, UVs, colors and textures to the rasterizer. The view script generates six projections, neutral shading and a silent turntable GIF.

## Scope

The rasterizer uses orthographic projection, a depth buffer, filtered shadows and approximate materials. Gem facets are opaque. Full light transport, gem refraction, skin scattering, fabric physics and individual finger deformation remain outside this demo. Test the weighted rig separately before animation. The local reader validates bytes. Review rendered views to judge appearance and report external compatibility only when tested.
