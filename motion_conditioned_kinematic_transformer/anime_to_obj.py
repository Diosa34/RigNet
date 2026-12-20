"""Export the canonical mesh in a DeformingThings4D .anime file as OBJ."""
import argparse
import struct
from pathlib import Path


def export_obj(source, target):
    with open(source, "rb") as f:
        frames, vertices, faces = struct.unpack("<iii", f.read(12))
        points = struct.unpack(f"<{vertices * 3}f", f.read(vertices * 3 * 4))
        triangles = struct.unpack(f"<{faces * 3}i", f.read(faces * 3 * 4))
    if frames < 1 or len(points) != vertices * 3 or len(triangles) != faces * 3:
        raise ValueError(f"Invalid or truncated .anime file: {source}")

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w") as f:
        for i in range(vertices):
            x, y, z = points[3*i:3*i+3]
            f.write(f"v {x:.8g} {y:.8g} {z:.8g}\n")
        for i in range(faces):
            a, b, c = triangles[3*i:3*i+3]
            if min(a, b, c) < 0 or max(a, b, c) >= vertices:
                raise ValueError(".anime face index is outside the vertex array")
            f.write(f"f {a+1} {b+1} {c+1}\n")
    return vertices, faces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="DeformingThings4D .anime file")
    parser.add_argument("output", type=Path, help="canonical rest-pose OBJ")
    args = parser.parse_args()
    vertices, faces = export_obj(args.input, args.output)
    print(f"saved {args.output}: {vertices} vertices, {faces} triangles")


if __name__ == "__main__":
    main()
