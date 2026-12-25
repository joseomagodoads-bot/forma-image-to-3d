#!/usr/bin/env python3
"""Rebuild the Brazil 10 study, run three offline examples, or compile a visual plan."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"


def run(*args):
    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    subprocess.run([sys.executable, "-B", *map(str, args)], env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("output"),
                        help="Output directory (default: output)")
    parser.add_argument("--previews", action="store_true",
                        help="Also render views with the bundled C++17 renderer")
    parser.add_argument("--high", action="store_true",
                        help="Double the Brazil study portrait and detail resolution")
    parser.add_argument("--frames", type=int, default=0, metavar="N",
                        help="Render N turntable views and an animated GIF for Brazil 10")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--examples", action="store_true",
                      help="Build the apple, mug and bottle examples")
    mode.add_argument("--image", type=Path, help="Image for a new visual plan")
    parser.add_argument("--plan", type=Path, help="JSON plan paired with --image")
    parser.add_argument("--analyze", action="store_true",
                        help="Only validate the image and plan and show the marked regions")
    args = parser.parse_args()
    if bool(args.image) != bool(args.plan):
        parser.error("Provide --image and --plan together. See reading.md.")
    if args.analyze and (not args.image or args.previews):
        parser.error("Use --analyze with --image and --plan alone.")
    if args.frames < 0:
        parser.error("--frames must be nonnegative.")
    if (args.frames or args.high) and (args.examples or args.image):
        parser.error("--frames and --high apply to the Brazil 10 study only.")

    out = args.out.resolve()
    keys = ("apple", "mug", "bottle")
    for directory in [out / key for key in keys] if args.examples else [out]:
        if (directory / "model.glb").exists():
            parser.error(f"A model already exists in {directory}. Choose another output directory.")

    def compile_plan(image, plan, folder):
        tool = "preflight.py" if args.analyze else "compile_reading.py"
        run(CODE / tool, "--image", image, "--plan", plan, "--out", folder,
            *(["--render"] if args.previews else []))

    if args.examples:
        # Write the generated inputs next to the results, keeping the source tree clean.
        with TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "fixtures.py"
            shutil.copyfile(ROOT / "examples" / "fixtures.py", fixture)
            run(fixture)
            for key in keys:
                target = out / key
                target.mkdir(parents=True, exist_ok=True)
                image = target / "input.png"
                shutil.copyfile(Path(tmp) / (key + ".png"), image)
                compile_plan(image, ROOT / "examples" / (key + ".json"), target)
    elif args.image:
        compile_plan(args.image, args.plan, out)
    else:
        flags = []
        if args.high:
            flags.append("--high")
        if args.previews or args.high or args.frames:
            flags.append("--previews")
        run(CODE / "export1121.py", "--out", out, "--frames", args.frames, "--samples", 80, *flags)
        run(ROOT / "audit" / "binary.py", out / "model.glb", out / "binary.json")
    print(f"Output directory: {out}")


if __name__ == "__main__":
    main()
