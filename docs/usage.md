# Using FORMA

[Overview](../README.md) · [Visual plan format](../reconstruction/reading.md) · [Workflow instructions](../skills/forma-image-to-3d/SKILL.md)

## Inspect the study

See the [comparison images](../README.md#brazil-10-character-study). The prebuilt character GLB, source reference and offline viewer are not in this source snapshot. Use the command below to generate the bundled synthetic examples.

## Use the workflow with an assistant

Copy the entire [forma-image-to-3d directory](../skills/forma-image-to-3d) into your host's skills directory. Keep its subfolders together. A host that accepts plain instructions can read the Markdown and run the scripts from the same directory. Python must be available to execute the build. A host that cannot see images needs a prepared plan.

For a new image, start with this prompt.

> Read this reference and describe the visible subject, the camera and the occluded areas. Record a visual plan, validate it against the source, and show the projected landmarks. Build the volumes and details in local code. Compare a render of the exported mesh with the reference, identify what you inferred and deliver the GLB with multiple views.

The model supplies visual interpretation. The local scripts carry out the measurements, geometry operations and rendering. If the host supports separate workers, it can assign components to them. Replaying an existing build runs the saved code and needs no model calls.

## Inspect a new object

For a single isolated object on transparent or uniform background, run the following from the repository root. Remove `--render` to skip C++ compilation.

```sh
python skills/forma-image-to-3d/scripts/reconstruct.py --subject-category object --image objects/bottle/input.png --form turned --out bottle-study --render
```

First run `python reconstruction/build.py --examples --out objects`. The three example plans illustrate different construction choices. To build only the apple, use its matching input and plan.

```sh
python reconstruction/build.py --image objects/apple/input.png --plan reconstruction/examples/apple.json --out apple-study
```

## Edit the reconstruction

Start with [the assembly order](../reconstruction/code/atelier.py), [the camera and reference transform](../reconstruction/code/pose.py), and [the material table](../reconstruction/code/finish.py). The [exporter](../reconstruction/code/export1121.py) writes the GLB and checks the equivalent renderer scene.

