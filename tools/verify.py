"""Verify the shipped files with the standard library. Run from any directory."""
import hashlib
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    manifest = ROOT / "validation" / "SHA256SUMS"
    entries = manifest.read_text(encoding="utf-8").splitlines()
    for line in entries:
        expected, rel = line.split("  ", 1)
        path = ROOT / rel
        require(path.resolve().is_relative_to(ROOT), f"Invalid path {rel}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        require(digest.hexdigest() == expected, f"Checksum mismatch for {rel}")
    print(f"{len(entries)} checksums passed.")
    for path in sorted((ROOT / "models").rglob("*.glb")):
        with path.open("rb") as stream:
            magic, version, length, size, kind = struct.unpack("<4sIII4s", stream.read(20))
            require((magic, version, length, kind) == (b"glTF", 2, path.stat().st_size, b"JSON"), path)
            doc = json.loads(stream.read(size))
        triangles = sum(doc["accessors"][p["indices"]]["count"] // 3
                        for m in doc["meshes"] for p in m["primitives"])
        require(triangles > 0, f"Empty geometry in {path.name}")
        if path.name == "brazil-10.glb":
            require((len(doc["meshes"]), triangles, len(doc["skins"][0]["joints"]),
                     len(doc["materials"]), len(doc["images"])) ==
                    (330, 968237, 20, 30, 21), "Unexpected Brazil 10 model counts")
        print(f"{path.name}   {triangles:,} triangles")


if __name__ == "__main__":
    main()
