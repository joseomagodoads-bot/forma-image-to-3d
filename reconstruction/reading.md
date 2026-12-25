# Visual plans

A visual plan records what you see in one image and where you estimate depth. Its coordinates, part relationships and color samples can travel between tools. The reader treats the JSON as data and never executes code supplied by a model.

Run these commands from `reconstruction/` with Python 3.10+, NumPy and Pillow. Optional previews use the bundled CPU renderer and a local C++17 compiler.

## Try the existing study

Rebuild Brazil 10 from the saved plan, calibrated coordinates and custom part generators.

```sh
python build.py --out output
python build.py --image ../references/brazil-10.jpeg --plan ref/plan.json --analyze --out review
```

The first command produces `model.glb`, a renderer scene in `model.f3`, texture maps and verification reports. The second command independently checks the source image and draws the 79 anchor points and 11 layer bounds in `review/regions.png`. Compare `review/reading.json` with [the saved reading](ref/reading.json). The boxes locate approximate regions. They do not specify exact masks.

Use a fresh output folder for each model build. For a full set of views and an 84-frame turntable, run the following command.

```sh
python build.py --out studio --previews --high --frames 84
```

[The task plan](audit/plan.json) records the original work assignments. Its `owned_path` values refer to the build workspace used during development. The extracted package keeps the working geometry modules in `code/`, the measurements in `ref/` and the independent binary audit in `audit/binary.py`.

## Start a different subject

Use a fresh plan for each image. Ask a model that can see the image to prepare the plan, or mark it by hand. A text-only model can work from a supplied plan. The local code does not send the image to a service.

Record the SHA-256 of the original file and the dimensions after applying the EXIF orientation.

```python
import hashlib
from pathlib import Path
from PIL import Image, ImageOps

path = Path("photo.png")
print(hashlib.sha256(path.read_bytes()).hexdigest())
with Image.open(path) as image:
    print(ImageOps.exif_transpose(image).size)
```

Supply these values, the image and a sample plan to the model. A useful prompt follows.

> Return one JSON object using the supplied schema. Isolate the main subject. Exclude scenery, interface elements and neighboring examples. Identify connections, overlaps, movable parts, surface details and genuine openings. Mark at least two named anchors. Use pixels with x increasing rightward, y downward and z toward the viewer. Estimate depth from proportions and joint positions. Separate observations from estimates and give a visible check for each part. Keep lettering, prints, seams and highlights on the surface. Use the parts method for articulated or composite subjects. If you cannot inspect the image, say so and stop.

This example describes a rounded body with a curved stem. Replace the digest, coordinates and measurements for the new source. For complete examples see [apple](examples/apple.json), [mug](examples/mug.json) and [bottle](examples/bottle.json).

```json
{
  "reference_sha256": "replace_with_the_source_digest",
  "size": [600, 600],
  "category": "object",
  "method": "parts",
  "camera": {"cx": 300, "floor": 540, "pitch": 0, "scale": 0.0036},
  "anchors": {"base": [300, 540, 0], "joint": [300, 180, 0], "tip": [385, 57, 35]},
  "parts": [
    {
      "id": "body", "parent": null, "role": "volume",
      "box": [116, 168, 485, 542], "anchors": ["base", "joint"],
      "sample": [290, 325], "axis": "y",
      "profiles": [[[300, 180, 0, 30, 30], [300, 245, 0, 144, 144], [300, 380, 0, 175, 175], [300, 530, 0, 108, 108], [300, 540, 0, 35, 35]]],
      "hidden": "Estimated circular sections", "test": "Broad horizontal base"
    },
    {
      "id": "stem", "parent": "body", "role": "strand",
      "box": [270, 40, 430, 204], "anchors": ["joint", "tip"],
      "color": "#6d4128", "axis": "path",
      "profiles": [[[300, 194, 0, 21, 18], [313, 112, 20, 15, 14], [385, 57, 35, 6, 6]]],
      "hidden": "Tip projects slightly forward", "test": "Stem meets body without a gap"
    }
  ]
}
```

## Check the plan

- Set `category` to `portrait`, `creature`, `object` or `subject`. Set `pitch` in degrees and `scale` in meters per pixel. The origin lies at image coordinates `[cx, floor]` when depth is zero.
- Name each part with a unique identifier. Start with a root volume, then place each child after its parent. The available roles are `volume`, `shell`, `strand`, `mark`, `void` and `joint`. A void indicates a physical opening that needs custom topology.
- Express `box` as left, top, right and bottom pixel coordinates. Set `sample` to an interior point away from glare for a median RGB sample, or supply an explicit hex `color`.
- For `parts`, define curves under `profiles`. Each curve takes 2 to 256 sections in the form `[x, y, z, radius, half_depth]`. Use positive radii and half-depths. Separate branching curves. Choose `y` for horizontal rings ordered from top to bottom or `path` for sections perpendicular to a curve.
- For a single isolated object, choose `medial` for rounded volumes, `turned` for a solid of revolution or `hollow` for an open vessel. These methods work from the silhouette and need no profiles. Use `python code/compile_reading.py --image photo.png --plan plan.json --out result --mask mask.png` to supply a white foreground mask on black.

Save the result as `plan.json`. Check the marked regions before building.

```sh
python build.py --image photo.png --plan plan.json --out review-new --analyze
python build.py --image photo.png --plan plan.json --out result --previews
python code/inspect_glb.py result/model.glb
```

For a reproducible trial, generate the three example images and their meshes. The second command below runs the same image-and-plan path on the apple alone.

```sh
python build.py --examples --out samples
python build.py --image samples/apple/input.png --plan examples/apple.json --out fruit --previews
```

## Refine a detailed subject

Profiles create closed volumes. Clothing folds, articulated joints, interior openings and individual facial details may require custom geometry. In a module-based study, list the relevant `modules` for each part instead of profiles. Use [the study coordinator](code/atelier.py) as a pattern for implementing and registering those generators. The `check_modules` function checks that the study provides each declared module. Running the generic profile compiler on a module-only plan will fail. Use the dedicated study build to run those modules.

Review the front, back, sides, top and bottom against each part's `test` field. Inspect joins, normals, openings and ground contact. Retain the `hidden` field as a record of estimated shapes. A frontal silhouette score measures projected overlap only. It cannot validate unseen surfaces. Keep the reference, plan and any custom generators together when transferring the study.
