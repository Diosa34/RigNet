"""Write a tiny articulated .anime example using only the Python standard library."""
import argparse
import math
import struct
from pathlib import Path


def make_anime(path, frames=12):
    # Two joined square panels, with the upper panel bending around the seam.
    rest = [
        (-0.5, 0.0, 0.0), (0.5, 0.0, 0.0),
        (-0.5, 1.0, 0.0), (0.5, 1.0, 0.0),
        (-0.5, 2.0, 0.0), (0.5, 2.0, 0.0),
    ]
    faces = [(0, 1, 3), (0, 3, 2), (2, 3, 5), (2, 5, 4)]
    positions = []

    for frame in range(frames):
        angle = 0.55 * math.sin(2 * math.pi * frame / frames)
        c, s = math.cos(angle), math.sin(angle)
        posed = []
        for x, y, z in rest:
            if y <= 1.0:
                posed.append((x, y, z))
            else:
                dy = y - 1.0
                posed.append((x * c - dy * s, 1.0 + x * s + dy * c, z))
        positions.append(posed)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<iii", frames, len(rest), len(faces)))
        f.write(struct.pack(f"<{len(rest) * 3}f", *(x for v in rest for x in v)))
        f.write(struct.pack(f"<{len(faces) * 3}i", *(i for face in faces for i in face)))
        for posed in positions[1:]:
            values = [posed[i][axis] - rest[i][axis] for i in range(len(rest)) for axis in range(3)]
            f.write(struct.pack(f"<{len(values)}f", *values))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", default="motion_conditioned_kinematic_transformer/data/synthetic_bend.anime")
    parser.add_argument("--frames", type=int, default=12)
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("frames must be at least 2")
    path = make_anime(args.output, args.frames)
    print(f"saved {path} ({args.frames} frames, 6 vertices, 4 triangles)")


if __name__ == "__main__":
    main()
