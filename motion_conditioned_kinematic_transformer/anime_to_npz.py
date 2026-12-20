"""Convert a DeformingThings4D .anime file to rest/sequence arrays."""
import argparse
import struct
from pathlib import Path

import numpy as np


def read_anime(path, stride=1, max_frames=None):
    with open(path, "rb") as f:
        frames, vertices, faces = struct.unpack("<iii", f.read(12))
        rest = np.fromfile(f, "<f4", vertices * 3).reshape(vertices, 3)
        np.fromfile(f, "<i4", faces * 3)  # topology is not needed by MCKT
        offsets = np.fromfile(f, "<f4")

    expected = (frames - 1) * vertices * 3
    if frames < 1 or vertices < 1 or offsets.size != expected:
        raise ValueError(f"Invalid .anime file: {path}")

    offsets = offsets.reshape(frames - 1, vertices, 3)
    seq = np.concatenate((rest[None], rest[None] + offsets), axis=0)[::stride]
    if max_frames:
        seq = seq[:max_frames]
    return rest, seq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="DeformingThings4D .anime file")
    parser.add_argument("output", type=Path, help="Output .npz file")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    if args.stride < 1 or (args.max_frames is not None and args.max_frames < 1):
        parser.error("stride and max-frames must be positive")

    rest, seq = read_anime(args.input, args.stride, args.max_frames)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, rest=rest, seq=seq)
    print(f"saved {args.output}: rest={rest.shape}, seq={seq.shape}")


if __name__ == "__main__":
    main()
