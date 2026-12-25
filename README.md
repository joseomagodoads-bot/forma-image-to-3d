# FORMA · Image to 3D

FORMA builds textured 3D geometry from a visual plan. Python produces meshes and glTF assets; a local C++17 CPU renderer produces previews. A person or a vision-capable assistant interprets the image. No external 3D reconstruction service is required. Detailed characters need subject-specific geometry, and hidden surfaces are inferred, not recovered from a single photo.

![Brazil 10: input illustration alongside views rendered from the reconstructed mesh](gallery/reference-vs-model.jpg)

## Run the examples

Use Python 3.10 or newer. The object study command generates its own inputs and builds an apple, a hollow mug and a bottle. Install a C++17 compiler and add `--previews` to render them.

```sh
python -m pip install -r requirements.txt
python reconstruction/build.py --examples --out objects
```

For your own subject, follow the [visual plan guide](reconstruction/reading.md) and the [portable workflow](skills/forma-image-to-3d/SKILL.md). The scripts generate geometry locally; they do not launch AI workers.

## Brazil 10 character study

[Progression](gallery/progression.jpg) · [Six views](gallery/six-views.jpg) · [Face close-up](gallery/face.jpg) · [Object studies](gallery/object-studies.jpg)

The layered result uses a weighted skeleton in the reference pose and separate surfaces for eyes, hair, fingers and clothing. The GLB has no animation clips; the turntable is a camera move. [Validation notes](docs/validation.md) cover the original bundled GLB. This source snapshot includes code, plans and compressed comparison previews; it does not yet include the prebuilt character GLB or its offline viewer. To reproduce the full-resolution GLB from this source:

```sh
python reconstruction/build.py --out brazil-10
```

The baseline build matched the original GLB byte for byte. The fidelity revision changes surface materials and hair details without changing the mesh or triangle counts, so it intentionally produces a new hash. Gallery comparisons on this page document the baseline. See the validation notes.

Start with [usage](docs/usage.md), [the reconstruction source](reconstruction/), or [the skill](skills/forma-image-to-3d/).
