# Portable visual reading

Use the host's multimodal model to describe a source once. A text-only host can use a reading prepared by someone who saw the image. The interpreter consumes JSON data without evaluating model-written code. Prepare a fresh reading for every new image.

## Prepare the input

Read the image after EXIF orientation correction. Compute its identity with `hashlib.sha256(Path(image).read_bytes()).hexdigest()` and its dimensions with `ImageOps.exif_transpose(Image.open(image)).size`. Supply those values and the image to a vision-capable host.

> Describe the supplied image as plain JSON in the format below. Isolate the main subject. Ignore scenery, interface elements and adjacent examples. Identify attachment points, depth order, moving parts, surface details and physical openings. Give at least two landmarks stable names. Use pixels with x right, y down and z toward the observer. Estimate z from proportions and joint relationships. Separate observation from inference. Give each part a test that can be checked in a turntable. Preserve letters, prints, seams and highlights as surface features. Use method parts for articulated or compound subjects. If you cannot see the image, report that limitation.

This example pairs a body of revolution and a curved stem. Replace all measurements and the digest with source-specific values.

```json
{
  "reference_sha256":"replace", "size":[600,600],
  "category":"object","method":"parts",
  "camera":{"cx":300,"floor":540,"pitch":0,"scale":0.0036},
  "anchors":{"base":[300,540,0],"joint":[300,180,0],"tip":[385,57,35]},
  "parts":[
    {"id":"body","parent":null,"role":"volume","box":[116,168,485,542],
     "anchors":["base","joint"],"sample":[290,325],"axis":"y",
     "profiles":[[[300,180,0,30,30],[300,245,0,144,144],[300,380,0,175,175],[300,530,0,108,108],[300,540,0,35,35]]],
     "hidden":"Estimated circular sections","test":"Wide level base"},
    {"id":"stem","parent":"body","role":"strand","box":[270,40,430,204],
     "anchors":["joint","tip"],"color":"#6d4128",
     "profiles":[[[300,194,0,21,18],[313,112,20,15,14],[385,57,35,6,6]]],
     "hidden":"Tip slightly forward","test":"Stem meets body without a gap"}
  ]
}
```

## Validate and build

1. Save the reading as `plan.json`. Set `category` to `portrait`, `creature`, `object` or `subject`. Use degrees for pitch and meters per pixel for scale. Boxes contain left, top, right and bottom pixel coordinates. Pick an interior sample away from highlights to measure median RGB or supply a hex color. List parents before children. Choose a role from `volume`, `shell`, `strand`, `mark`, `void` and `joint`. Only a void indicates a physical cut. Specify the required topology separately.
2. Run `python scripts/preflight.py --image input.png --plan plan.json --out reading`. Check `regions.png` and correct misplaced boxes. The boxes provide approximate coverage. Read camera data, metric landmarks, measured colors and layers from `reading.json`.
3. For a simple, single object use `medial`, `hollow` or `turned` and omit `profiles`. For assemblies and pose guides give each part one or more curves as `profiles`. Each curve has at least two sections of the form `[x,y,z,radius,half_depth]`. Choose `axis: "y"` for horizontal rings ordered from top to bottom, or `axis: "path"` for sections perpendicular to the curve. Use positive radii and separate branches. Run `python scripts/compile_reading.py --image input.png --plan plan.json --out trial --render`. An isolated object can take `--mask`. Check anatomy, joints, normals and openings in six views. The compiler generates closed volumes. Holes and fabric need explicit geometry.
4. For custom work omit `profiles` and declare `"modules":["producer_name"]` per part. Program the modules from the landmarks, set the manifest's `visual_plan` path and run `generate_project.py` or a custom coordinator. Ensure `check_modules` accepts the actual producer list. Include clothing, textures, eyes, hair and joints where needed. Treat profiles as a pose sketch for complex figures.
5. Reopen the GLB and compare the render against each part's test. Correct failed details. Treat only documented source regions as observed. Transfer the reference, reading and modules together between hosts. A host without execution can author a reading but cannot verify a GLB.
